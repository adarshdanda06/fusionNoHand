"""User-tunable configuration for the gesture bridge.

Override any of these via environment variables (prefix ``GB_``) or by editing
this file. Environment variables are handy for quick tuning without touching
source, e.g. ``GB_CAMERA_INDEX=1 python gesture_bridge.py``.
"""

from __future__ import annotations

import os

import protocol


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


# --- Network ---------------------------------------------------------------
HOST = os.environ.get("GB_HOST", protocol.DEFAULT_HOST)
PORT = _env_int("GB_PORT", protocol.DEFAULT_PORT)

# --- Camera ----------------------------------------------------------------
CAMERA_INDEX = _env_int("GB_CAMERA_INDEX", 0)
FRAME_WIDTH = _env_int("GB_FRAME_WIDTH", 640)
FRAME_HEIGHT = _env_int("GB_FRAME_HEIGHT", 480)
FLIP_HORIZONTAL = _env_bool("GB_FLIP", True)  # mirror so motion feels natural

# --- MediaPipe -------------------------------------------------------------
MAX_HANDS = _env_int("GB_MAX_HANDS", 2)
DET_CONF = _env_float("GB_DET_CONF", 0.6)
TRACK_CONF = _env_float("GB_TRACK_CONF", 0.5)

# --- Classifier ------------------------------------------------------------
# "rule" (default, no training) or "lstm" (requires a trained model file).
CLASSIFIER = os.environ.get("GB_CLASSIFIER", "rule")
LSTM_MODEL_PATH = os.environ.get("GB_LSTM_MODEL", "models/gesture_lstm.keras")

# --- Runtime ---------------------------------------------------------------
SHOW_PREVIEW = _env_bool("GB_PREVIEW", True)   # debug window with landmarks
HEARTBEAT_HZ = _env_float("GB_HEARTBEAT_HZ", 1.0)
