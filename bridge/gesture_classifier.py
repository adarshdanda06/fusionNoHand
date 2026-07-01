"""Dynamic gesture classification over MediaPipe hand-landmark sequences.

Design
------
The classifier is deliberately split into two layers:

1. ``FeatureExtractor`` -- turns a frame's raw 21 landmarks (per hand) into a
   small, scale/translation-invariant feature vector. Both the rule-based and
   the LSTM paths consume these features, so a model trained on them transfers
   to live capture without change.

2. A classifier that consumes a *sliding window* of feature vectors and emits a
   discrete gesture. Two implementations are provided:

     * ``RuleBasedClassifier`` -- zero-training, deterministic temporal logic.
       This is the default and what the working prototype ships with. It is
       robust enough for the three target dynamic gestures (pinch-zoom, spread,
       collapse) and is fully unit-testable.

     * ``LSTMClassifier`` -- optional drop-in that loads a trained CNN+LSTM
       (see ``lstm_model.py`` / ``train.py``) and classifies the same window.
       Selected via config; falls back to rule-based if TensorFlow / a model
       file is unavailable.

Landmark indexing follows MediaPipe Hands:
    0 wrist, 4 thumb tip, 8 index tip, 12 middle tip, 16 ring tip, 20 pinky tip.
Each landmark is (x, y, z) normalized to the image; x,y in [0,1].
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

from protocol import (
    GESTURE_ASSEMBLE,
    GESTURE_EXPLODE,
    GESTURE_NONE,
    GESTURE_ZOOM_IN,
    GESTURE_ZOOM_OUT,
)

# MediaPipe landmark indices we care about.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
INDEX_MCP = 5   # index knuckle -- used as a hand-size reference

Landmark = Tuple[float, float, float]
Hand = Sequence[Landmark]  # 21 landmarks


def _dist(a: Landmark, b: Landmark) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _hand_scale(hand: Hand) -> float:
    """A translation/zoom-invariant size reference for one hand.

    Wrist -> index-knuckle distance is stable across finger poses, so we use it
    to normalize other distances (a pinch measured in "hand widths" is the same
    whether the hand is near or far from the camera)."""
    s = _dist(hand[WRIST], hand[INDEX_MCP])
    return s if s > 1e-6 else 1e-6


@dataclass
class FrameFeatures:
    """Compact per-frame features derived from one or two hands.

    All distances are normalized by hand scale so they are invariant to how far
    the hand is from the camera.
    """

    num_hands: int
    pinch: float          # thumb-index distance / hand_scale (1 hand); small = pinched
    spread: float         # normalized distance between the two hands' centers
    palm_x: float         # mean hand center x (for optional pan, unused here)
    palm_y: float

    def as_vector(self) -> List[float]:
        return [float(self.num_hands), self.pinch, self.spread, self.palm_x, self.palm_y]


class FeatureExtractor:
    """Stateless: maps a list of hands (0, 1, or 2) to ``FrameFeatures``."""

    @staticmethod
    def _center(hand: Hand) -> Tuple[float, float]:
        return hand[WRIST][0], hand[WRIST][1]

    def extract(self, hands: Sequence[Hand]) -> FrameFeatures:
        num = len(hands)
        if num == 0:
            return FrameFeatures(0, pinch=1.0, spread=0.0, palm_x=0.5, palm_y=0.5)

        if num == 1:
            h = hands[0]
            scale = _hand_scale(h)
            pinch = _dist(h[THUMB_TIP], h[INDEX_TIP]) / scale
            cx, cy = self._center(h)
            return FrameFeatures(1, pinch=pinch, spread=0.0, palm_x=cx, palm_y=cy)

        # Two (or more; we use the first two) hands.
        h0, h1 = hands[0], hands[1]
        c0, c1 = self._center(h0), self._center(h1)
        # Normalize inter-hand distance by average hand scale so it is
        # invariant to distance from the camera.
        scale = (_hand_scale(h0) + _hand_scale(h1)) / 2.0
        spread = math.dist(c0, c1) / (scale if scale > 1e-6 else 1e-6)
        pinch0 = _dist(h0[THUMB_TIP], h0[INDEX_TIP]) / _hand_scale(h0)
        return FrameFeatures(
            2,
            pinch=pinch0,
            spread=spread,
            palm_x=(c0[0] + c1[0]) / 2.0,
            palm_y=(c0[1] + c1[1]) / 2.0,
        )


@dataclass
class ClassifierConfig:
    window: int = 12               # frames in the sliding window (~0.4s @30fps)
    # Zoom (single-hand pinch open/close) --------------------------------
    zoom_deadzone: float = 0.06    # min normalized pinch change to count
    zoom_gain: float = 1.2         # maps pinch delta -> zoom magnitude
    # Explode / assemble (two-hand spread) -------------------------------
    # Fractional change of inter-hand spread over the window, measured as a
    # ratio so explode (spread grows) and assemble (spread shrinks) use the same
    # threshold. 0.9 => spread must grow/shrink by ~90% (ratio >= 1.9).
    spread_explode_delta: float = 0.9   # min fractional spread increase
    spread_assemble_delta: float = 0.9  # min fractional spread decrease
    min_spread_frames: int = 6          # sustained frames required
    # Debounce: min frames between two discrete gesture emissions.
    cooldown_frames: int = 20


@dataclass
class RuleBasedClassifier:
    """Deterministic temporal classifier over a sliding feature window.

    Emits at most one discrete gesture per call to :meth:`update`. Continuous
    zoom is reported separately via the returned ``zoom_delta`` so the caller can
    stream smooth zoom while still getting discrete explode/assemble events.
    """

    config: ClassifierConfig = field(default_factory=ClassifierConfig)
    _window: Deque[FrameFeatures] = field(default_factory=deque, init=False)
    _cooldown: int = field(default=0, init=False)

    def reset(self) -> None:
        self._window.clear()
        self._cooldown = 0

    def update(self, feat: FrameFeatures) -> Tuple[str, float, float]:
        """Feed one frame's features.

        Returns ``(gesture_name, confidence, zoom_delta)`` where ``gesture_name``
        is ``GESTURE_NONE`` when no discrete gesture fired this frame, and
        ``zoom_delta`` is a continuous per-frame zoom amount (0 when idle).
        """
        w = self._window
        w.append(feat)
        while len(w) > self.config.window:
            w.popleft()

        if self._cooldown > 0:
            self._cooldown -= 1

        zoom_delta = self._compute_zoom(feat)

        # Discrete gestures take priority and are debounced.
        if self._cooldown == 0 and len(w) >= self.config.min_spread_frames:
            g, conf = self._detect_two_hand()
            if g != GESTURE_NONE:
                self._cooldown = self.config.cooldown_frames
                return g, conf, 0.0

        return GESTURE_NONE, 0.0, zoom_delta

    # -- continuous single-hand pinch zoom -----------------------------------
    def _compute_zoom(self, feat: FrameFeatures) -> float:
        if feat.num_hands != 1 or len(self._window) < 2:
            return 0.0
        prev = self._window[-2]
        if prev.num_hands != 1:
            return 0.0
        d = feat.pinch - prev.pinch  # opening pinch (fingers apart) => +ve
        if abs(d) < self.config.zoom_deadzone:
            return 0.0
        # Opening the pinch (spreading thumb+index) zooms IN; closing zooms OUT.
        return d * self.config.zoom_gain

    # -- discrete two-hand spread / collapse ---------------------------------
    def _detect_two_hand(self) -> Tuple[str, float]:
        frames = [f for f in self._window if f.num_hands >= 2]
        if len(frames) < self.config.min_spread_frames:
            return GESTURE_NONE, 0.0
        start = max(frames[0].spread, 1e-6)
        end = max(frames[-1].spread, 1e-6)

        # Symmetric fractional change via ratio: growth uses end/start, shrink
        # uses start/end, so a spread that doubles and one that halves score the
        # same magnitude. Subtract 1 to express it as a fractional change.
        grow = end / start - 1.0
        shrink = start / end - 1.0

        if grow >= self.config.spread_explode_delta:
            conf = min(1.0, grow / (self.config.spread_explode_delta * 2))
            return GESTURE_EXPLODE, 0.5 + 0.5 * conf
        if shrink >= self.config.spread_assemble_delta:
            conf = min(1.0, shrink / (self.config.spread_assemble_delta * 2))
            return GESTURE_ASSEMBLE, 0.5 + 0.5 * conf
        return GESTURE_NONE, 0.0


class LSTMClassifier:
    """Optional trained-model classifier.

    Lazily imports TensorFlow so the rule-based path has zero heavy deps. If the
    model or TF is missing, :meth:`available` returns False and callers should
    fall back to :class:`RuleBasedClassifier`.
    """

    def __init__(self, model_path: str, config: Optional[ClassifierConfig] = None):
        self.config = config or ClassifierConfig()
        self.model_path = model_path
        self._model = None
        self._window: Deque[List[float]] = deque(maxlen=self.config.window)
        self._cooldown = 0
        # Index order must match training (see train.py LABELS).
        self._labels = [GESTURE_NONE, GESTURE_EXPLODE, GESTURE_ASSEMBLE,
                        GESTURE_ZOOM_IN, GESTURE_ZOOM_OUT]

    def available(self) -> bool:
        if self._model is not None:
            return True
        try:
            import os
            import tensorflow as tf  # noqa: F401  (heavy import, done lazily)
            if not os.path.exists(self.model_path):
                return False
            self._model = tf.keras.models.load_model(self.model_path)
            return True
        except Exception:
            return False

    def update(self, feat: FrameFeatures) -> Tuple[str, float, float]:
        if not self.available():
            return GESTURE_NONE, 0.0, 0.0
        self._window.append(feat.as_vector())
        if self._cooldown > 0:
            self._cooldown -= 1
        if len(self._window) < self.config.window:
            return GESTURE_NONE, 0.0, 0.0

        import numpy as np
        x = np.asarray([list(self._window)], dtype="float32")  # (1, T, F)
        probs = self._model.predict(x, verbose=0)[0]
        idx = int(probs.argmax())
        conf = float(probs[idx])
        name = self._labels[idx]
        if name == GESTURE_NONE or conf < 0.6 or self._cooldown > 0:
            return GESTURE_NONE, 0.0, 0.0
        self._cooldown = self.config.cooldown_frames
        return name, conf, 0.0
