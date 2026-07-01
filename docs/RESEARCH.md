# Gesture-Recognition Approaches: Comparison & Recommendation

This document surveys three practical open-source approaches for turning a
webcam feed into the three **dynamic** gestures this project needs
(pinch-zoom, two-hand spread → explode, two-hand collapse → reassemble), and
recommends one.

All three share the same front end: **MediaPipe Hands** extracts 21 3-D
landmarks per hand per frame. That decision is not really up for debate —
MediaPipe's palm-detector + landmark-regressor pipeline already solves
detection and tracking on-CPU in real time, so none of the options below need a
raw-pixel CNN. The real question is what consumes the landmark *sequence*.

---

## Option A — MediaPipe Gesture Recognizer (task API) as a baseline

MediaPipe ships a bundled `GestureRecognizer` task with a canned model that
classifies a handful of **static** poses (open palm, closed fist, pointing,
thumbs up/down, victory, pinch). It runs the Hands graph plus a small embedded
classifier head.

- **Latency:** excellent, ~10–20 ms/frame on CPU; it's the same graph we'd run
  anyway plus a tiny head.
- **Accuracy:** high on its trained *static* classes, out of the box.
- **Setup complexity:** lowest — `pip install mediapipe`, download one `.task`
  file, done. No training.
- **The catch:** it recognizes **static poses, not motion**. "Spread apart" vs.
  "come together" are the *same* two open palms at different instants — the
  canned model cannot tell them apart, because it has no temporal context and no
  two-hand relational features. You'd have to bolt your own motion logic on top
  of its pose labels anyway. Great as a *baseline* and for a pinch on/off
  trigger; insufficient alone for explode/assemble.

## Option B — Jester-trained CNN-LSTM (or CNN over landmark frames + LSTM)

The [20BN-Jester](https://www.qualcomm.com/developer/software/jester-dataset)
dataset is 148k short clips of 27 dynamic hand gestures, including
"Zooming In/Out With Two Fingers", "Pulling Hand In", and
"Sliding Two Fingers" — conceptually close to what we want. The classic recipe
is a CNN-LSTM over *video frames*.

- **Accuracy:** strong on dynamic gestures — this is exactly what Jester is for.
- **The catch (raw-video variant):** training/fine-tuning a video CNN-LSTM is
  heavy (GPU, hours), the model is large, and inference wants a GPU for good
  latency. It also re-solves hand localization that MediaPipe already gives us
  for free.
- **The pragmatic variant we actually use:** keep MediaPipe as the front end and
  run the temporal model over **landmark feature sequences** instead of pixels.
  A small 1-D-CNN-over-time + LSTM (see `bridge/lstm_model.py`, ~30k params)
  learns the motion from `(T, F)` feature windows. Training is minutes on CPU,
  inference is sub-millisecond, and you can pretrain on Jester-style clips (run
  MediaPipe over them to produce landmark sequences) or on your own recordings
  (`record_dataset.py`). This is the "CNN-LSTM hybrid" the brief asks about,
  done cheaply.

## Option C — DTW / template matching on landmark trajectories

Record one or a few reference landmark trajectories per gesture and classify a
live window by **Dynamic Time Warping** distance to the templates.

- **Setup complexity:** very low — a handful of recorded templates, no neural
  net, `dtw-python` or ~40 lines by hand.
- **Latency:** fine for a few short templates; O(window × template) per class.
- **Accuracy:** good for *distinctive, well-separated* trajectories (our three
  are), but brittle to speed variation, handedness, and needs per-user
  templates to stay sharp. Scales poorly as gestures/vocabulary grow.

---

## Recommendation

**Ship a rule-based temporal classifier over MediaPipe landmark features as the
default, with the small CNN-LSTM (Option B, landmark variant) as an optional,
drop-in upgrade.** Keep the MediaPipe Gesture Recognizer (Option A) in mind as
the baseline you compare against.

Why this ordering, given the actual gesture set:

| Criterion | Rule-based (default) | CNN-LSTM (opt-in) | MP Recognizer | DTW |
|---|---|---|---|---|
| Latency (added over MediaPipe) | ~0 ms | <1 ms | ~1 ms | ~1–5 ms |
| Accuracy on our 3 dynamic gestures | High* | Highest | Low alone | Medium |
| Setup complexity | Lowest (no model) | Low (mins to train) | Lowest | Low |
| Training data needed | None | Synthetic or ~20 takes/gesture | None | Few templates |
| Robustness as vocabulary grows | Poor | Best | N/A | Poor |

\* Our three gestures are *geometrically distinctive* — a pinch is a single-hand
thumb–index distance change; explode/assemble are a two-hand separation
growing/shrinking. These are cleanly separable with a few normalized features
and a sliding-window threshold, **no learning required**. That makes a
deterministic classifier the highest value-for-effort choice: zero training,
zero model file, fully unit-testable (`tests/test_gesture_classifier.py`), and
tunable in one config dataclass.

The CNN-LSTM matters the moment you want to **grow the vocabulary** (rotate,
pan, section, measure…) or handle sloppier, more natural motion where hand-tuned
thresholds start to fight each other. Because both paths consume the **same
feature vectors** (`FrameFeatures.as_vector`), you can train the model on
synthetic or recorded data and flip to it with `GB_CLASSIFIER=lstm` — no
rewiring. `train.py` even trains a working model on synthetic data in minutes so
the whole train → save → load → infer path is exercised before you record a
single real clip.

**Bottom line:** rule-based for the prototype (best latency + zero setup for a
small, distinctive gesture set); CNN-LSTM landmark model when the gesture set or
robustness demands grow; MediaPipe Gesture Recognizer as the reference baseline.
