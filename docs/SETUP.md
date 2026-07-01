# Setup & Install

There are **two** environments to set up, kept deliberately separate:

1. **The bridge** — an ordinary Python venv on your machine that runs the
   webcam + MediaPipe + classifier. This is where all the heavy CV/ML packages
   live.
2. **The Fusion add-in** — pure-Python code loaded by Fusion 360's own
   interpreter. It needs **no external packages** (standard library only), which
   is exactly why the CV stack lives in a separate process (see
   `docs/ARCHITECTURE.md`).

---

## 1. Bridge environment (webcam + ML)

MediaPipe currently publishes wheels for **CPython 3.10 / 3.11**. If your system
Python is 3.12+, create the venv with a 3.11 interpreter.

```bash
cd bridge

# Create an isolated venv (use python3.11 explicitly if your default is newer).
python3.11 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs `mediapipe`, `opencv-python`, and NumPy (<2.0, since
MediaPipe 0.10.x is not NumPy-2 compatible). TensorFlow is **commented out** —
you only need it for the optional trained classifier.

Quick check that the camera and MediaPipe work:

```bash
python gesture_bridge.py        # opens a preview window with hand landmarks
```

Press `q` to quit. If it can't open the camera, set the index:
`GB_CAMERA_INDEX=1 python gesture_bridge.py`.

### macOS / Windows camera permissions
- **macOS:** the first run prompts for Camera access (System Settings →
  Privacy & Security → Camera). Grant it to your terminal / IDE.
- **Windows:** Settings → Privacy → Camera → allow desktop apps.

---

## 2. Fusion 360 add-in

The add-in is the `fusion_addin/GestureControl/` folder. Install it via Fusion's
add-in manager:

1. In Fusion 360: **Utilities → Add-Ins → Scripts and Add-Ins** (or press
   `Shift+S`).
2. Go to the **Add-Ins** tab, click the **green “+”** next to “My Add-Ins”, and
   select the `fusion_addin/GestureControl/` folder.
   - Alternatively, copy/symlink `GestureControl/` into Fusion's add-ins dir:
     - **macOS:** `~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns/`
     - **Windows:** `%APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns\`
3. Select **GestureControl** and click **Run**. A dialog confirms it is
   listening on `127.0.0.1:8765`.
   - Tick **Run on Startup** if you want it always on.

The add-in has no pip dependencies; it ships its own copy of `protocol.py`.

---

## 3. Run the whole thing

Order doesn't matter — each side reconnects to the other.

1. **Open an assembly** in Fusion (multiple components so explode is visible).
2. **Run the GestureControl add-in** (step 2 above).
3. **Start the bridge:**
   ```bash
   cd bridge && source .venv/bin/activate
   python gesture_bridge.py
   ```
4. Perform gestures in front of the webcam:
   - **One hand, open/close a thumb-index pinch** → zoom in / out.
   - **Two hands, pull apart** → explode the assembly.
   - **Two hands, bring together** → reassemble.

The bridge preview shows the link status (`link:OK` when connected to the
add-in) and the current gesture.

---

## 4. Optional: the trained CNN-LSTM classifier

The rule-based classifier needs none of this. To use the learned model instead:

```bash
cd bridge && source .venv/bin/activate
pip install tensorflow==2.16.1          # or tensorflow-cpu / tensorflow-macos

# Train on synthetic data (minutes on CPU) to verify the full path:
python train.py --synthetic --epochs 15 --out models/gesture_lstm.keras

# Or record your own data first, then train on it:
python record_dataset.py --label explode  --out data/recordings/explode.ndjson
python record_dataset.py --label assemble --out data/recordings/assemble.ndjson
python record_dataset.py --label zoom_in  --out data/recordings/zoom_in.ndjson
# ...one file per gesture, ~20-40 takes each...
python train.py --data data/recordings --epochs 30 --out models/gesture_lstm.keras

# Run the bridge with the trained model:
GB_CLASSIFIER=lstm GB_LSTM_MODEL=models/gesture_lstm.keras python gesture_bridge.py
```

If TensorFlow or the model file is missing, the bridge logs a warning and falls
back to the rule-based classifier automatically.

---

## 5. Tuning

All tunables are environment variables (bridge) or `config.py` values.

| Knob | Where | Effect |
|---|---|---|
| `GB_CAMERA_INDEX` | env | which webcam |
| `GB_PREVIEW=0` | env | run headless (no preview window) |
| `GB_CLASSIFIER=lstm` | env | use trained model |
| `zoom_gain`, `zoom_deadzone` | `gesture_classifier.ClassifierConfig` | pinch-zoom feel |
| `spread_explode_delta` / `spread_assemble_delta` | same | how big a spread triggers explode/assemble |
| `cooldown_frames` | same | debounce between discrete gestures |
| `ZOOM_SENSITIVITY`, `EXPLODE_FACTOR` | add-in `config.py` | camera zoom rate, how far parts fly apart |

---

## 6. Run the tests

The hardware-free core (protocol + classifier logic) is unit-tested:

```bash
pip install pytest
python -m pytest tests/ -q
```

These run with no webcam, MediaPipe, or TensorFlow — they drive the classifier
with synthetic landmark sequences.

## Troubleshooting

- **`link:no add-in` in the preview:** the add-in isn't running or a firewall is
  blocking loopback `8765`. Start the add-in; confirm the “listening” dialog.
- **MediaPipe wheel won't install:** you're likely on Python 3.12+. Recreate the
  venv with 3.11.
- **Explode does nothing:** make sure the active document is a design with
  multiple top-level components/occurrences; explode moves top-level
  occurrences of the root component.
- **Fusion shows a handler error dialog:** the traceback is included — it means a
  Design API call raised on the main thread; file it with the trace.
