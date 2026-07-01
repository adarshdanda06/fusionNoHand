"""Socket client that streams gesture events to the Fusion 360 add-in.

Resilient by design: the CV loop must never crash or block because the add-in
socket is down. ``EventSender.send`` silently buffers/drops when disconnected and
reconnects lazily in a background thread.
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Optional

import protocol


class EventSender:
    def __init__(self, host: str = protocol.DEFAULT_HOST,
                 port: int = protocol.DEFAULT_PORT,
                 reconnect_interval: float = 2.0) -> None:
        self.host = host
        self.port = port
        self.reconnect_interval = reconnect_interval
        self._sock: Optional[socket.socket] = None
        self._lock = threading.Lock()
        self._connected = False
        self._stop = False
        self._last_connect_attempt = 0.0

    # -- connection management ----------------------------------------------
    def _try_connect(self) -> None:
        now = time.time()
        if now - self._last_connect_attempt < self.reconnect_interval:
            return
        self._last_connect_attempt = now
        try:
            s = socket.create_connection((self.host, self.port), timeout=1.0)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._sock = s
                self._connected = True
            # Handshake.
            self._raw_send(protocol.hello())
        except OSError:
            with self._lock:
                self._sock = None
                self._connected = False

    def _raw_send(self, data: bytes) -> bool:
        with self._lock:
            s = self._sock
        if s is None:
            return False
        try:
            s.sendall(data)
            return True
        except OSError:
            with self._lock:
                self._sock = None
                self._connected = False
            return False

    @property
    def connected(self) -> bool:
        return self._connected

    # -- public API ----------------------------------------------------------
    def send(self, data: bytes) -> None:
        """Send pre-encoded bytes (see ``protocol.*`` helpers). Non-blocking;
        drops the message if disconnected and schedules a reconnect."""
        if not self._connected:
            self._try_connect()
        if self._connected:
            self._raw_send(data)

    def send_gesture(self, name: str, confidence: float = 1.0, meta=None) -> None:
        self.send(protocol.gesture_event(name, confidence, meta))

    def send_zoom(self, delta: float) -> None:
        self.send(protocol.zoom_event(delta))

    def send_heartbeat(self) -> None:
        self.send(protocol.heartbeat())

    def close(self) -> None:
        self._stop = True
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
            self._sock = None
            self._connected = False
