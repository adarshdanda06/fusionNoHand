"""Tests for the wire protocol and the identical-copy invariant."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bridge"))

import protocol  # noqa: E402


def test_gesture_event_roundtrip():
    raw = protocol.gesture_event(protocol.GESTURE_EXPLODE, 0.87, {"hands": 2})
    dec = protocol.NDJSONDecoder()
    msgs = list(dec.feed(raw))
    assert len(msgs) == 1
    m = msgs[0]
    assert m["type"] == protocol.TYPE_GESTURE
    assert m["name"] == protocol.GESTURE_EXPLODE
    assert abs(m["confidence"] - 0.87) < 1e-6
    assert m["meta"]["hands"] == 2
    assert m["v"] == protocol.PROTOCOL_VERSION


def test_zoom_event_sign():
    dec = protocol.NDJSONDecoder()
    (m,) = list(dec.feed(protocol.zoom_event(-0.25)))
    assert m["type"] == protocol.TYPE_ZOOM
    assert m["delta"] == -0.25


def test_decoder_handles_split_and_joined_frames():
    a = protocol.heartbeat()
    b = protocol.zoom_event(0.1)
    dec = protocol.NDJSONDecoder()
    # Feed a partial frame, then the rest plus a whole second frame.
    split = a[:5]
    rest = a[5:] + b
    assert list(dec.feed(split)) == []
    msgs = list(dec.feed(rest))
    assert [m["type"] for m in msgs] == [protocol.TYPE_HEARTBEAT, protocol.TYPE_ZOOM]


def test_decoder_skips_corrupt_line():
    dec = protocol.NDJSONDecoder()
    good = protocol.heartbeat()
    msgs = list(dec.feed(b"{not json}\n" + good))
    assert len(msgs) == 1
    assert msgs[0]["type"] == protocol.TYPE_HEARTBEAT


def test_unknown_gesture_rejected():
    try:
        protocol.gesture_event("wiggle")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown gesture")


def test_protocol_copies_identical():
    """The add-in ships its own copy; it must match the bridge copy byte-for-byte."""
    here = os.path.dirname(__file__)
    a = os.path.join(here, "..", "bridge", "protocol.py")
    b = os.path.join(here, "..", "fusion_addin", "GestureControl", "protocol.py")
    with open(a, "rb") as fa, open(b, "rb") as fb:
        assert fa.read() == fb.read(), "protocol.py copies have diverged"
