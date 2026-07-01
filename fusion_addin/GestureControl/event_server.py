"""Background TCP server for the Fusion add-in.

Runs on a daemon thread, accepts one bridge connection at a time, decodes NDJSON
gesture events, and hands them to Fusion's main thread. Because the Fusion API is
main-thread-only, we do NOT touch any adsk object here. Instead each incoming
message is queued and a Fusion ``CustomEvent`` is fired; Fusion invokes the
registered handler on the main thread, which drains the queue (see
``GestureControl.py``).
"""

import json
import queue
import socket
import threading
import time

import protocol


class GestureServer:
    def __init__(self, app, host, port, custom_event_id):
        self._app = app
        self._host = host
        self._port = port
        self._event_id = custom_event_id
        self._queue = queue.Queue()
        self._thread = None
        self._sock = None
        self._stop = threading.Event()
        self._last_msg_time = 0.0
        self._connected = False

    # -- lifecycle -----------------------------------------------------------
    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, daemon=True,
                                        name="GestureServer")
        self._thread.start()

    def stop(self):
        self._stop.set()
        try:
            if self._sock:
                self._sock.close()
        except OSError:
            pass

    @property
    def connected(self):
        return self._connected and (time.time() - self._last_msg_time) < 10.0

    def drain(self):
        """Pop all queued messages (call from Fusion's main thread)."""
        msgs = []
        while True:
            try:
                msgs.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return msgs

    # -- server thread -------------------------------------------------------
    def _serve(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._sock.bind((self._host, self._port))
            self._sock.listen(1)
            self._sock.settimeout(1.0)
        except OSError as exc:
            self._enqueue_error(f"bind failed on {self._host}:{self._port}: {exc}")
            return

        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._connected = True
            self._handle_client(conn)
            self._connected = False

    def _handle_client(self, conn):
        conn.settimeout(1.0)
        decoder = protocol.NDJSONDecoder()
        with conn:
            while not self._stop.is_set():
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break  # client disconnected
                for msg in decoder.feed(chunk):
                    self._last_msg_time = time.time()
                    # Heartbeats keep the link alive but need no main-thread work.
                    if msg.get("type") == protocol.TYPE_HEARTBEAT:
                        continue
                    self._queue.put(msg)
                    self._fire()

    def _fire(self):
        # Wake Fusion's main thread; payload is unused (we drain the queue).
        try:
            self._app.fireCustomEvent(self._event_id, "")
        except Exception:
            # If the app is tearing down, ignore.
            pass

    def _enqueue_error(self, text):
        self._queue.put({"type": "error", "message": text})
        self._fire()
