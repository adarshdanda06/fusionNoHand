"""Add-in side configuration (mirrors bridge/config.py where relevant)."""

import protocol

# Socket the add-in listens on for the bridge process. Loopback only.
HOST = protocol.DEFAULT_HOST
PORT = protocol.DEFAULT_PORT

# Custom event id used to marshal socket-thread events onto Fusion's main thread.
CUSTOM_EVENT_ID = "GestureControl_GestureEvent"

# Zoom sensitivity: multiplies the continuous `delta` from the bridge before it
# is applied to the camera. Larger => more aggressive zoom per gesture.
ZOOM_SENSITIVITY = 0.6

# How far components fly apart on explode, as a multiple of the assembly's
# bounding-box size. 0.5 = each component offset up to half the model size.
EXPLODE_FACTOR = 0.6

# Drop bridge link if no heartbeat/message within this many seconds.
LINK_TIMEOUT_S = 5.0
