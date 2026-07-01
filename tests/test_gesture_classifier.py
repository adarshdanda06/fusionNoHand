"""Tests for the rule-based dynamic gesture classifier.

These exercise the full feature-extraction + temporal-logic path using synthetic
landmark sequences, so they run with no webcam, MediaPipe, or TensorFlow.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bridge"))

from gesture_classifier import (  # noqa: E402
    ClassifierConfig,
    FeatureExtractor,
    RuleBasedClassifier,
)
from protocol import (  # noqa: E402
    GESTURE_ASSEMBLE,
    GESTURE_EXPLODE,
    GESTURE_NONE,
)


def _hand(cx, cy, pinch):
    """Minimal 21-landmark hand with meaningful wrist/MCP/thumb/index tips."""
    hand = [(cx, cy, 0.0)] * 21
    hand = list(hand)
    hand[0] = (cx, cy, 0.0)              # wrist
    hand[5] = (cx + 0.12, cy - 0.02, 0.0)  # index MCP => scale ~0.12
    gap = pinch * 0.12
    hand[4] = (cx + 0.10, cy - 0.10 - gap / 2, 0.0)  # thumb tip
    hand[8] = (cx + 0.10, cy - 0.10 + gap / 2, 0.0)  # index tip
    return hand


def _run(clf, fx, frame_hands):
    """Feed a list of per-frame hand-lists; return the fired discrete gestures
    and the accumulated zoom."""
    fired = []
    total_zoom = 0.0
    for hands in frame_hands:
        feat = fx.extract(hands)
        name, conf, zoom = clf.update(feat)
        if name != GESTURE_NONE:
            fired.append(name)
        total_zoom += zoom
    return fired, total_zoom


def test_two_hand_spread_triggers_explode():
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = []
    for i in range(12):
        d = 0.05 + 0.35 * (i / 11)  # hands move apart
        frames.append([_hand(0.5 - d, 0.5, 0.5), _hand(0.5 + d, 0.5, 0.5)])
    fired, _ = _run(clf, fx, frames)
    assert GESTURE_EXPLODE in fired
    assert GESTURE_ASSEMBLE not in fired


def test_two_hand_collapse_triggers_assemble():
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = []
    for i in range(12):
        d = 0.40 - 0.35 * (i / 11)  # hands come together
        frames.append([_hand(0.5 - d, 0.5, 0.5), _hand(0.5 + d, 0.5, 0.5)])
    fired, _ = _run(clf, fx, frames)
    assert GESTURE_ASSEMBLE in fired
    assert GESTURE_EXPLODE not in fired


def test_single_hand_pinch_open_zooms_in():
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = []
    for i in range(10):
        pinch = 0.3 + 1.2 * (i / 9)  # pinch opens => zoom in
        frames.append([_hand(0.5, 0.5, pinch)])
    fired, zoom = _run(clf, fx, frames)
    assert fired == []          # no discrete gestures for pure zoom
    assert zoom > 0             # net zoom-in


def test_single_hand_pinch_close_zooms_out():
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = []
    for i in range(10):
        pinch = 1.5 - 1.2 * (i / 9)  # pinch closes => zoom out
        frames.append([_hand(0.5, 0.5, pinch)])
    _, zoom = _run(clf, fx, frames)
    assert zoom < 0


def test_idle_produces_nothing():
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = [[_hand(0.5, 0.5, 0.8)] for _ in range(20)]
    fired, zoom = _run(clf, fx, frames)
    assert fired == []
    assert abs(zoom) < 1e-6


def test_cooldown_prevents_double_fire():
    """A sustained spread should fire explode once, not every frame."""
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = []
    for i in range(30):
        d = min(0.40, 0.05 + 0.35 * (i / 11))
        frames.append([_hand(0.5 - d, 0.5, 0.5), _hand(0.5 + d, 0.5, 0.5)])
    fired, _ = _run(clf, fx, frames)
    assert fired.count(GESTURE_EXPLODE) == 1


def test_scale_invariance_hands_far_from_camera():
    """Same gesture, smaller apparent hands (farther away) => same result."""
    fx = FeatureExtractor()
    clf = RuleBasedClassifier(ClassifierConfig())
    frames = []
    for i in range(12):
        # Shrink both hand size and separation proportionally.
        d = (0.05 + 0.35 * (i / 11)) * 0.5
        h0 = _hand(0.5 - d, 0.5, 0.5)
        h1 = _hand(0.5 + d, 0.5, 0.5)
        # Halve hand scale by moving index MCP closer to wrist.
        for h in (h0, h1):
            h[5] = (h[0][0] + 0.06, h[0][1] - 0.01, 0.0)
        frames.append([h0, h1])
    fired, _ = _run(clf, fx, frames)
    assert GESTURE_EXPLODE in fired
