"""Shared wire protocol between the CV/ML bridge and the Fusion 360 add-in.

This module is intentionally dependency-free (standard library only) so that it
can be imported by BOTH:

  * the external Python process that runs MediaPipe + the gesture classifier, and
  * the Fusion 360 add-in, which runs inside Fusion's own sandboxed CPython.

A copy of this file lives in ``fusion_addin/GestureControl/protocol.py`` so the
add-in does not need anything on ``sys.path`` outside its own folder. The two
copies must stay byte-for-byte identical; ``tests/test_protocol.py`` enforces
that.

Wire format
-----------
Events are newline-delimited JSON ("NDJSON") over a TCP socket on localhost.
One JSON object per line, UTF-8 encoded, terminated by ``\n``. NDJSON is used
(rather than a length-prefixed binary frame) because it is trivial to debug with
``nc``/``telnet`` and cheap to parse on both ends.

Every message is a dict with at least a ``type`` field.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Iterator, Optional

# --- Protocol constants ------------------------------------------------------

PROTOCOL_VERSION = 1

# Default localhost endpoint. Loopback only -- we never bind to 0.0.0.0 so the
# socket is not reachable from other machines on the network.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# Message types -------------------------------------------------------------
TYPE_HELLO = "hello"          # handshake, sent by bridge on connect
TYPE_GESTURE = "gesture"      # a recognized dynamic gesture (discrete)
TYPE_ZOOM = "zoom"            # a continuous zoom delta
TYPE_HEARTBEAT = "heartbeat"  # keep-alive, lets the add-in detect a dead bridge
TYPE_ACK = "ack"              # add-in -> bridge acknowledgement (optional)

# Gesture names (discrete events) -------------------------------------------
GESTURE_EXPLODE = "explode"       # spread / pull-apart -> explode assembly
GESTURE_ASSEMBLE = "assemble"     # collapse / hands-together -> reassemble
GESTURE_ZOOM_IN = "zoom_in"       # discrete zoom-in (fallback to continuous)
GESTURE_ZOOM_OUT = "zoom_out"     # discrete zoom-out
GESTURE_NONE = "none"             # explicit "no gesture" / idle

ALL_GESTURES = (
    GESTURE_EXPLODE,
    GESTURE_ASSEMBLE,
    GESTURE_ZOOM_IN,
    GESTURE_ZOOM_OUT,
    GESTURE_NONE,
)


# --- Encoders ----------------------------------------------------------------

def _now_ms() -> int:
    return int(time.time() * 1000)


def encode(msg: Dict[str, Any]) -> bytes:
    """Serialize a message dict to a single NDJSON line (bytes, incl. newline)."""
    if "type" not in msg:
        raise ValueError("message is missing required 'type' field")
    msg.setdefault("v", PROTOCOL_VERSION)
    msg.setdefault("ts", _now_ms())
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def hello(client: str = "gesture-bridge") -> bytes:
    return encode({"type": TYPE_HELLO, "client": client})


def gesture_event(name: str, confidence: float = 1.0,
                  meta: Optional[Dict[str, Any]] = None) -> bytes:
    """Build a discrete gesture event.

    Parameters
    ----------
    name : one of ``ALL_GESTURES``.
    confidence : classifier confidence in [0, 1].
    meta : optional extra payload (e.g. which hands, magnitude).
    """
    if name not in ALL_GESTURES:
        raise ValueError(f"unknown gesture {name!r}; expected one of {ALL_GESTURES}")
    payload: Dict[str, Any] = {
        "type": TYPE_GESTURE,
        "name": name,
        "confidence": round(float(confidence), 4),
    }
    if meta:
        payload["meta"] = meta
    return encode(payload)


def zoom_event(delta: float) -> bytes:
    """Continuous zoom. ``delta`` > 0 zooms in, < 0 zooms out.

    The magnitude is a unitless scale factor exponent; the add-in decides how to
    map it onto ``Camera`` distance (see ``fusion_actions.apply_zoom``).
    """
    return encode({"type": TYPE_ZOOM, "delta": round(float(delta), 5)})


def heartbeat() -> bytes:
    return encode({"type": TYPE_HEARTBEAT})


def ack(for_type: str) -> bytes:
    return encode({"type": TYPE_ACK, "for": for_type})


# --- Decoder -----------------------------------------------------------------

class NDJSONDecoder:
    """Incremental NDJSON decoder for a byte stream from a socket.

    Sockets deliver arbitrary chunk boundaries, so we buffer partial lines and
    only yield complete, parsed JSON objects. Malformed lines are skipped
    (returned via ``on_error`` if provided) rather than crashing the reader.
    """

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> Iterator[Dict[str, Any]]:
        """Feed raw bytes; yield each complete decoded message."""
        self._buf.extend(chunk)
        while True:
            nl = self._buf.find(b"\n")
            if nl == -1:
                break
            line = bytes(self._buf[:nl])
            del self._buf[: nl + 1]
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                # Skip corrupt frame; a downstream heartbeat will resync us.
                continue
            if isinstance(obj, dict) and "type" in obj:
                yield obj
