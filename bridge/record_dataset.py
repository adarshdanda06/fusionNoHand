"""Record labeled gesture sequences for training the CNN+LSTM classifier.

Captures webcam frames, extracts the same feature vectors the classifier uses,
and appends them to an NDJSON file that ``train.py --data`` can consume.

Usage:
    python record_dataset.py --label explode --out data/recordings/explode.ndjson

Controls (in the preview window):
    SPACE  start/stop recording a take
    q      quit

Each "take" is written as one JSON line: {"label": ..., "features": [[...], ...]}.
Record ~20-40 takes per gesture, varying speed/position, for a robust model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import config
from gesture_classifier import FeatureExtractor
from protocol import ALL_GESTURES


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, choices=list(ALL_GESTURES))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        import cv2
    except ImportError:
        print("OpenCV not installed; see docs/SETUP.md", file=sys.stderr)
        return 2
    from landmark_extractor import MediaPipeHands

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    hands = MediaPipeHands(config.MAX_HANDS, config.DET_CONF, config.TRACK_CONF)
    fx = FeatureExtractor()

    recording = False
    take: list = []
    takes_written = 0
    print(f"[record] label={args.label} -> {args.out}. SPACE=toggle take, q=quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            if config.FLIP_HORIZONTAL:
                frame = cv2.flip(frame, 1)
            hand_list, raw = hands.process_with_raw(frame)
            if recording:
                take.append(fx.extract(hand_list).as_vector())

            hands.draw(frame, raw)
            msg = f"REC ({len(take)})" if recording else f"idle  takes:{takes_written}"
            cv2.putText(frame, f"{args.label}: {msg}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if recording else (0, 255, 0), 2)
            cv2.imshow("Record (SPACE=take, q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                recording = not recording
                if not recording and take:
                    with open(args.out, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"label": args.label,
                                             "features": take}) + "\n")
                    takes_written += 1
                    print(f"[record] wrote take with {len(take)} frames "
                          f"(total {takes_written})")
                    take = []
    finally:
        cap.release()
        hands.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
