"""Train the optional CNN+LSTM gesture classifier.

Two data sources are supported, so you can start with zero real recordings:

1. ``--synthetic`` (default): generates parametric landmark sequences for each
   gesture using the same geometry the rule-based classifier assumes (pinch
   open/close, two-hand spread/collapse, idle jitter). This produces a model
   that reproduces the rule-based behavior and, more importantly, verifies the
   whole train -> save -> load -> infer path end to end.

2. ``--data DIR``: load recorded sessions saved by ``record_dataset`` (NDJSON of
   ``{"label": str, "features": [[...], ...]}``), e.g. exported from your own
   captures or converted from an open dataset (Jester, HaGRID). See
   docs/RESEARCH.md for how these datasets map onto our feature space.

Usage
-----
    python train.py --synthetic --epochs 15 --out models/gesture_lstm.keras
    python train.py --data data/recordings --epochs 30

The saved ``.keras`` file is what ``LSTMClassifier`` loads at runtime
(``GB_CLASSIFIER=lstm``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import List, Tuple

from gesture_classifier import ClassifierConfig, FeatureExtractor
from protocol import (
    GESTURE_ASSEMBLE,
    GESTURE_EXPLODE,
    GESTURE_NONE,
    GESTURE_ZOOM_IN,
    GESTURE_ZOOM_OUT,
)

# Label index order MUST match LSTMClassifier._labels.
LABELS = [GESTURE_NONE, GESTURE_EXPLODE, GESTURE_ASSEMBLE,
          GESTURE_ZOOM_IN, GESTURE_ZOOM_OUT]
LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}


# --- Synthetic landmark generation ------------------------------------------
def _one_hand(cx: float, cy: float, pinch: float) -> List[Tuple[float, float, float]]:
    """Build a plausible 21-landmark hand with a given center and pinch gap.

    Only the landmarks the feature extractor reads (wrist, index MCP, thumb tip,
    index tip) need to be geometrically meaningful; the rest are filled in
    nearby so the array shape is valid."""
    hand = [(cx, cy, 0.0) for _ in range(21)]
    hand[0] = (cx, cy, 0.0)               # wrist
    hand[5] = (cx + 0.12, cy - 0.02, 0.0)  # index MCP -> hand scale ~0.12
    # Thumb + index tips separated by `pinch` * scale.
    gap = pinch * 0.12
    hand[4] = (cx + 0.10, cy - 0.10 - gap / 2, 0.0)   # thumb tip
    hand[8] = (cx + 0.10, cy - 0.10 + gap / 2, 0.0)   # index tip
    return hand


def _sequence(label: str, T: int, jitter: float = 0.01) -> List[List[float]]:
    fx = FeatureExtractor()
    frames: List[List[float]] = []
    for t in range(T):
        p = t / max(T - 1, 1)
        j = lambda: random.uniform(-jitter, jitter)  # noqa: E731
        if label == GESTURE_ZOOM_IN:      # pinch opens
            hands = [_one_hand(0.5 + j(), 0.5 + j(), pinch=0.3 + 1.2 * p)]
        elif label == GESTURE_ZOOM_OUT:   # pinch closes
            hands = [_one_hand(0.5 + j(), 0.5 + j(), pinch=1.5 - 1.2 * p)]
        elif label == GESTURE_EXPLODE:    # two hands move apart
            d = 0.05 + 0.35 * p
            hands = [_one_hand(0.5 - d + j(), 0.5 + j(), 0.5),
                     _one_hand(0.5 + d + j(), 0.5 + j(), 0.5)]
        elif label == GESTURE_ASSEMBLE:   # two hands come together
            d = 0.40 - 0.35 * p
            hands = [_one_hand(0.5 - d + j(), 0.5 + j(), 0.5),
                     _one_hand(0.5 + d + j(), 0.5 + j(), 0.5)]
        else:                              # GESTURE_NONE: steady idle
            hands = [_one_hand(0.5 + j(), 0.5 + j(), pinch=0.8 + j())]
        frames.append(fx.extract(hands).as_vector())
    return frames


def make_synthetic(n_per_class: int, window: int):
    import numpy as np

    X, y = [], []
    for label in LABELS:
        for _ in range(n_per_class):
            seq = _sequence(label, window)
            X.append(seq)
            y.append(LABEL_TO_IDX[label])
    X = np.asarray(X, dtype="float32")
    y = np.asarray(y, dtype="int64")
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


def load_recordings(data_dir: str, window: int):
    """Load NDJSON recordings and slice them into fixed windows."""
    import numpy as np

    X, y = [], []
    for fn in os.listdir(data_dir):
        if not fn.endswith(".ndjson"):
            continue
        with open(os.path.join(data_dir, fn), "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                label = rec["label"]
                feats = rec["features"]
                if label not in LABEL_TO_IDX or len(feats) < window:
                    continue
                # Sliding windows with 50% overlap.
                step = max(window // 2, 1)
                for s in range(0, len(feats) - window + 1, step):
                    X.append(feats[s:s + window])
                    y.append(LABEL_TO_IDX[label])
    if not X:
        raise SystemExit(f"no usable recordings found in {data_dir}")
    return np.asarray(X, "float32"), np.asarray(y, "int64")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--synthetic", action="store_true",
                    help="train on generated data (default if --data omitted)")
    ap.add_argument("--data", help="directory of *.ndjson recordings")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--per-class", type=int, default=400,
                    help="synthetic sequences per class")
    ap.add_argument("--out", default="models/gesture_lstm.keras")
    args = ap.parse_args()

    cfg = ClassifierConfig()
    window = cfg.window

    if args.data:
        X, y = load_recordings(args.data, window)
        print(f"[train] loaded {len(X)} windows from {args.data}")
    else:
        X, y = make_synthetic(args.per_class, window)
        print(f"[train] generated {len(X)} synthetic windows")

    from lstm_model import build_model

    n_features = X.shape[2]
    model = build_model(window, n_features, len(LABELS))
    model.fit(X, y, epochs=args.epochs, batch_size=64,
              validation_split=0.15, verbose=2)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    print(f"[train] saved model -> {args.out}")
    print(f"[train] run live with: GB_CLASSIFIER=lstm "
          f"GB_LSTM_MODEL={args.out} python gesture_bridge.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
