"""GestureControl -- Fusion 360 add-in entry point.

Wires together:
    socket server (bg thread)  --fireCustomEvent-->  main-thread handler
                                                          |
                                                          v
                                              fusion_actions (zoom / explode)

Fusion calls ``run`` when the add-in starts and ``stop`` when it stops. The
socket server receives gesture events from the external CV bridge; each event
triggers a Fusion CustomEvent so the actual Design API calls happen on the main
thread (Fusion's API is not thread-safe).
"""

import traceback

import adsk.core
import adsk.fusion

import config
import protocol
from event_server import GestureServer
from fusion_actions import ExplodeController, apply_zoom

# Handles kept at module scope so they are not garbage-collected while running.
_app = None
_ui = None
_server = None
_custom_event = None
_handler = None
_explode = None


class _GestureEventHandler(adsk.core.CustomEventHandler):
    """Runs on Fusion's main thread whenever the server fires the custom event."""

    def notify(self, args):
        try:
            if _server is None:
                return
            for msg in _server.drain():
                _dispatch(msg)
        except Exception:
            if _ui:
                _ui.messageBox("GestureControl handler failed:\n{}".format(
                    traceback.format_exc()))


def _dispatch(msg):
    mtype = msg.get("type")
    if mtype == protocol.TYPE_ZOOM:
        apply_zoom(_app, float(msg.get("delta", 0.0)))
    elif mtype == protocol.TYPE_GESTURE:
        name = msg.get("name")
        if name == protocol.GESTURE_EXPLODE:
            _explode.explode(_app)
        elif name == protocol.GESTURE_ASSEMBLE:
            _explode.assemble(_app)
        elif name == protocol.GESTURE_ZOOM_IN:
            apply_zoom(_app, +0.5)
        elif name == protocol.GESTURE_ZOOM_OUT:
            apply_zoom(_app, -0.5)
    elif mtype == "error" and _ui:
        _ui.messageBox("GestureControl: {}".format(msg.get("message")))


def run(context):
    global _app, _ui, _server, _custom_event, _handler, _explode
    try:
        _app = adsk.core.Application.get()
        _ui = _app.userInterface
        _explode = ExplodeController()

        # Register the custom event used to marshal work onto the main thread.
        # Unregister any stale registration first (survives add-in reloads).
        try:
            _app.unregisterCustomEvent(config.CUSTOM_EVENT_ID)
        except Exception:
            pass
        _custom_event = _app.registerCustomEvent(config.CUSTOM_EVENT_ID)
        _handler = _GestureEventHandler()
        _custom_event.add(_handler)

        _server = GestureServer(_app, config.HOST, config.PORT,
                                config.CUSTOM_EVENT_ID)
        _server.start()

        _ui.messageBox(
            "GestureControl started.\n"
            "Listening for the gesture bridge on {}:{}.\n\n"
            "Now run the bridge:\n"
            "    python gesture_bridge.py".format(config.HOST, config.PORT))
    except Exception:
        if _ui:
            _ui.messageBox("GestureControl failed to start:\n{}".format(
                traceback.format_exc()))


def stop(context):
    global _app, _ui, _server, _custom_event, _handler, _explode
    try:
        if _server:
            _server.stop()
            _server = None
        if _custom_event and _handler:
            _custom_event.remove(_handler)
        try:
            if _app:
                _app.unregisterCustomEvent(config.CUSTOM_EVENT_ID)
        except Exception:
            pass
        _custom_event = None
        _handler = None
        _explode = None
        if _ui:
            _ui.messageBox("GestureControl stopped.")
    except Exception:
        if _ui:
            _ui.messageBox("GestureControl failed to stop:\n{}".format(
                traceback.format_exc()))
