"""Gesture bridge -- main entry point for the CV/ML pipeline.

Pipeline per frame:
    webcam --> MediaPipe Hands --> FeatureExtractor --> classifier --> socket

Run:
    python gesture_bridge.py            # rule-based, with debug preview
    GB_CLASSIFIER=lstm python gesture_bridge.py
    GB_PREVIEW=0 python gesture_bridge.py   # headless

Press 'q' in the preview window (or Ctrl-C) to quit.

This module imports OpenCV / MediaPipe lazily inside ``main`` so that the rest of
the package (protocol, classifier, tests) works on machines without them.
"""

from __future__ import annotations

import sys
import time

import config
from event_sender import EventSender
from gesture_classifier import (
    ClassifierConfig,
    FeatureExtractor,
    LSTMClassifier,
    RuleBasedClassifier,
)
from protocol import GESTURE_NONE


def _build_classifier():
    cfg = ClassifierConfig()
    if config.CLASSIFIER == "lstm":
        clf = LSTMClassifier(config.LSTM_MODEL_PATH, cfg)
        if clf.available():
            print(f"[bridge] using LSTM model: {config.LSTM_MODEL_PATH}")
            return clf
        print("[bridge] LSTM unavailable (missing TF or model); "
              "falling back to rule-based classifier.", file=sys.stderr)
    return RuleBasedClassifier(cfg)


def main() -> int:
    try:
        import cv2
    except ImportError:
        print("[bridge] OpenCV not installed. See docs/SETUP.md "
              "(pip install -r requirements.txt).", file=sys.stderr)
        return 2

    from landmark_extractor import MediaPipeHands

    sender = EventSender(config.HOST, config.PORT)
    extractor = FeatureExtractor()
    classifier = _build_classifier()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        print(f"[bridge] cannot open camera {config.CAMERA_INDEX}", file=sys.stderr)
        return 3

    hands = MediaPipeHands(config.MAX_HANDS, config.DET_CONF, config.TRACK_CONF)
    print(f"[bridge] streaming gestures to {config.HOST}:{config.PORT} "
          f"(classifier={config.CLASSIFIER}). Press 'q' or Ctrl-C to quit.")

    last_hb = 0.0
    hb_period = 1.0 / max(config.HEARTBEAT_HZ, 0.1)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            if config.FLIP_HORIZONTAL:
                frame = cv2.flip(frame, 1)

            hand_list, raw = hands.process_with_raw(frame)
            feat = extractor.extract(hand_list)
            name, conf, zoom_delta = classifier.update(feat)

            if abs(zoom_delta) > 1e-6:
                sender.send_zoom(zoom_delta)
            if name != GESTURE_NONE:
                sender.send_gesture(name, conf, meta={"hands": feat.num_hands})
                print(f"[bridge] gesture: {name} ({conf:.2f})")

            now = time.time()
            if now - last_hb >= hb_period:
                sender.send_heartbeat()
                last_hb = now

            if config.SHOW_PREVIEW:
                hands.draw(frame, raw)
                status = "OK" if sender.connected else "no add-in"
                cv2.putText(frame, f"link:{status}  zoom:{zoom_delta:+.2f}",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 0) if sender.connected else (0, 0, 255), 2)
                if name != GESTURE_NONE:
                    cv2.putText(frame, name.upper(), (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
                cv2.imshow("Gesture Bridge (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        hands.close()
        sender.close()
        if config.SHOW_PREVIEW:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
