"""CNN + LSTM hybrid model for dynamic gesture classification.

Architecture rationale
-----------------------
Input is a sequence of per-frame feature vectors (see
``gesture_classifier.FrameFeatures.as_vector`` -> length ``F``), stacked into a
window of ``T`` frames -> shape ``(T, F)``.

  * A 1-D CNN slides over the time axis to pick up short spatial-temporal
    patterns (e.g. the shape of a pinch closing) -- cheap and translation
    invariant in time.
  * An LSTM then integrates those local patterns over the whole window to model
    the *motion* (spread vs. collapse vs. steady) -- this is what separates a
    dynamic gesture from a static pose.
  * A dense softmax head outputs one of the gesture classes.

The model is small (~30k params) so inference is sub-millisecond on CPU, keeping
end-to-end latency dominated by MediaPipe rather than the classifier.

Requires TensorFlow; import lazily via ``build_model`` so the rest of the package
has no hard TF dependency.
"""

from __future__ import annotations

from typing import Sequence


def build_model(window: int, n_features: int, n_classes: int):
    """Construct and compile the CNN+LSTM model.

    Parameters
    ----------
    window : number of frames per input window (T).
    n_features : per-frame feature dimension (F).
    n_classes : number of gesture classes.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential(name="gesture_cnn_lstm")
    model.add(layers.Input(shape=(window, n_features)))
    # Local temporal patterns.
    model.add(layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv1D(32, kernel_size=3, padding="same", activation="relu"))
    # Motion over the window.
    model.add(layers.LSTM(48, return_sequences=False))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(32, activation="relu"))
    model.add(layers.Dense(n_classes, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def summary(window: int = 12, n_features: int = 5, n_classes: int = 5) -> str:
    """Return the model summary as a string (for docs / sanity checks)."""
    model = build_model(window, n_features, n_classes)
    lines: Sequence[str] = []
    collected = []
    model.summary(print_fn=collected.append)
    return "\n".join(collected)


if __name__ == "__main__":
    print(summary())
