"""Thin wrapper around MediaPipe Hands.

Isolated in its own module so that everything else (classifier, protocol, tests)
stays importable on machines without MediaPipe / OpenCV installed. The heavy
imports happen inside ``__init__`` so ``import landmark_extractor`` is cheap.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

Landmark = Tuple[float, float, float]
Hand = List[Landmark]


class MediaPipeHands:
    """Extracts up to ``max_hands`` sets of 21 landmarks from BGR frames."""

    def __init__(self, max_hands: int = 2, det_conf: float = 0.6,
                 track_conf: float = 0.5) -> None:
        import mediapipe as mp  # heavy import, kept local

        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        self._drawing = mp.solutions.drawing_utils
        self._conns = mp.solutions.hands.HAND_CONNECTIONS

    def process(self, frame_bgr) -> List[Hand]:
        """Return a list of hands, each a list of 21 (x, y, z) tuples.

        Hands are sorted left-to-right by wrist x so that "hand 0" / "hand 1" are
        stable frame-to-frame (important for the two-hand spread gesture)."""
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)
        hands: List[Hand] = []
        if result.multi_hand_landmarks:
            for hlms in result.multi_hand_landmarks:
                hand: Hand = [(lm.x, lm.y, lm.z) for lm in hlms.landmark]
                hands.append(hand)
        hands.sort(key=lambda h: h[0][0])  # sort by wrist x
        return hands

    def draw(self, frame_bgr, hands_raw) -> None:
        """Overlay landmarks for the debug preview window (best-effort)."""
        if not hands_raw:
            return
        for hlms in hands_raw:
            self._drawing.draw_landmarks(frame_bgr, hlms, self._conns)

    def process_with_raw(self, frame_bgr) -> Tuple[List[Hand], Sequence]:
        """Like :meth:`process` but also returns MediaPipe's raw result for
        drawing the debug overlay."""
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)
        hands: List[Hand] = []
        raw = result.multi_hand_landmarks or []
        for hlms in raw:
            hands.append([(lm.x, lm.y, lm.z) for lm in hlms.landmark])
        # Keep hands and raw in the same (sorted) order.
        order = sorted(range(len(hands)), key=lambda i: hands[i][0][0]) if hands else []
        hands = [hands[i] for i in order]
        raw = [raw[i] for i in order]
        return hands, raw

    def close(self) -> None:
        self._hands.close()
