# fusionNoHand — Gesture-Controlled Fusion 360

Control the Fusion 360 viewport and assembly explode state with **webcam hand
gestures** instead of the mouse/keyboard.

| Gesture | Action |
|---|---|
| One hand — open/close a thumb-index **pinch** | Zoom in / out |
| Two hands — **pull apart** | Explode the assembly (components fly outward) |
| Two hands — **bring together** | Reassemble (collapse the explode) |

It works by running a lightweight computer-vision pipeline outside Fusion
(MediaPipe hand landmarks → a temporal gesture classifier) and streaming
recognized gestures into a Fusion 360 add-in over a local socket. The add-in
calls Fusion's Design API to move the camera and the assembly's components.

```
webcam ─▶ MediaPipe Hands ─▶ features ─▶ classifier ─▶ socket ─▶ Fusion add-in ─▶ Design API
         └──────────────── bridge process (your venv) ─────────┘   └── Fusion's Python ──┘
```

## Repository layout

```
bridge/                       # External CV/ML process (your own Python venv)
  gesture_bridge.py           #   main loop: webcam → landmarks → classify → send
  landmark_extractor.py       #   MediaPipe Hands wrapper
  gesture_classifier.py       #   FeatureExtractor + Rule-based & LSTM classifiers
  lstm_model.py               #   optional CNN+LSTM model definition
  train.py                    #   train the model (synthetic or recorded data)
  record_dataset.py           #   capture labeled gesture takes
  event_sender.py             #   resilient socket client
  protocol.py                 #   shared NDJSON wire protocol
  config.py                   #   env-var tunables
  requirements.txt

fusion_addin/GestureControl/  # Fusion 360 add-in (Fusion's embedded Python)
  GestureControl.py           #   add-in entry: run()/stop()
  GestureControl.manifest
  event_server.py             #   bg-thread socket server → fireCustomEvent
  fusion_actions.py           #   apply_zoom + explode/assemble via Design API
  config.py
  protocol.py                 #   identical copy of the wire protocol

docs/
  RESEARCH.md                 # 3 gesture-recognition approaches + recommendation
  ARCHITECTURE.md             # single-process vs. bridge; Fusion API constraints
  SETUP.md                    # full install / run / train / tuning guide

tests/                        # hardware-free unit tests (protocol + classifier)
```

## Quick start

Full instructions (camera permissions, add-in install, training) are in
**[docs/SETUP.md](docs/SETUP.md)**. In brief:

```bash
# 1. Bridge (needs Python 3.10/3.11 for MediaPipe wheels)
cd bridge
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python gesture_bridge.py          # preview window with live hand landmarks

# 2. In Fusion 360: Utilities → Add-Ins (Shift+S) → add the
#    fusion_addin/GestureControl/ folder → Run. Then open an assembly and
#    make gestures at the webcam.
```

## Design decisions (the short version)

- **Recognition approach:** a **rule-based temporal classifier over MediaPipe
  landmark features** by default — zero training, ~0 ms added latency, fully
  unit-tested — with an optional drop-in **CNN+LSTM** for when the gesture
  vocabulary grows. Full trade-off analysis vs. the MediaPipe Gesture Recognizer
  and DTW template matching in **[docs/RESEARCH.md](docs/RESEARCH.md)**.
- **Process architecture:** a **two-process bridge**, because Fusion's embedded
  Python is sandboxed (hard to install MediaPipe/OpenCV into) and single-threaded
  for API calls. The CV stack runs in its own venv and streams events over
  loopback TCP; inside Fusion a background socket thread marshals each event onto
  the main thread via `fireCustomEvent`. Rationale and the rejected alternatives
  are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Tests

```bash
pip install pytest && python -m pytest tests/ -q
```

The protocol and the full feature-extraction + classification logic are tested
with synthetic landmark sequences, so the suite runs with **no webcam,
MediaPipe, or TensorFlow**.

## Status & limitations

This is a working prototype.

- Explode is implemented by radially translating top-level occurrences (the
  Design API doesn't expose Fusion's native exploded-view feature); it restores
  exact original transforms on reassemble.
- Gesture thresholds are tuned for clearly-separated motions; see the tuning
  table in `docs/SETUP.md` if a gesture is too eager or too sluggish.
- The Fusion API calls (`fusion_actions.py`, `event_server.py`) require a running
  Fusion 360 instance to exercise; the platform-independent core is what the test
  suite covers.
