# Process Architecture

## The Fusion 360 Python constraint that forces the design

Fusion 360 add-ins run inside **Fusion's own embedded CPython** interpreter,
which is:

1. **Sandboxed / hard to extend with binary wheels.** MediaPipe and OpenCV are
   large native packages with their own protobuf/absl/NumPy ABI requirements.
   Installing them *into* Fusion's interpreter is fragile and unsupported —
   Autodesk can (and does) change the bundled Python, and native extension
   modules frequently fail to import there. You do not want your CV stack's
   dependency graph coupled to Fusion's.
2. **Single-threaded for API calls.** Every Design/UI API call must happen on
   Fusion's main thread. Blocking that thread (e.g. a 30 fps camera loop) would
   freeze the entire application.
3. **GUI-hostile to camera windows.** Running an OpenCV `imshow` preview or a
   camera capture loop next to Fusion's own event loop is asking for trouble.

Those three points rule out the "single process, host everything inside Fusion"
option. So the decision is straightforward.

## Decision: two-process **bridge** architecture

```
┌──────────────────────────────┐         localhost TCP          ┌──────────────────────────────┐
│  External Python (your venv) │   NDJSON gesture events        │  Fusion 360 add-in           │
│  "the bridge"                │  ───────────────────────────▶  │  (Fusion's embedded CPython) │
│                              │        127.0.0.1:8765          │                              │
│  webcam ─▶ OpenCV            │                                │  GestureServer (bg thread)   │
│         ─▶ MediaPipe Hands   │                                │      │ fireCustomEvent        │
│         ─▶ FeatureExtractor  │                                │      ▼                        │
│         ─▶ classifier        │                                │  CustomEventHandler          │
│         ─▶ EventSender ──────┼── socket ──────────────────────▶ (MAIN thread)                │
│                              │                                │      ▼                        │
│  requirements.txt deps live  │                                │  fusion_actions:              │
│  here, isolated from Fusion  │                                │   apply_zoom / explode /      │
│                              │                                │   assemble  (Design API)      │
└──────────────────────────────┘                                └──────────────────────────────┘
```

- **Transport: localhost TCP with newline-delimited JSON (NDJSON).** Chosen over
  a named pipe because it's identical on Windows and macOS (Fusion's two
  platforms), needs no extra libraries on either end, and is trivially
  debuggable (`nc 127.0.0.1 8765`). It binds to loopback only, so it is not
  reachable off-machine. The framing/encoding lives in a single shared
  `protocol.py` that both sides import (byte-for-byte identical copies; a test
  enforces that).

- **Threading model inside Fusion.** The socket server runs on a **daemon
  background thread** so it never blocks Fusion's UI. It must never call the
  Design API directly (not thread-safe). Instead, for each decoded event it
  enqueues the message and calls `Application.fireCustomEvent(...)`. Fusion
  dispatches the registered `CustomEventHandler` on the **main thread**, which
  drains the queue and performs the actual API calls. This
  `fireCustomEvent` → `CustomEventHandler` hop is Autodesk's documented,
  supported pattern for getting work from a worker thread onto Fusion's main
  thread, and it is the crux of why this design is safe.

- **Resilience / decoupling.** Either process can start first and restart
  independently. The bridge's `EventSender` buffers/drops and lazily reconnects
  when the add-in isn't up; the add-in's server keeps `listen()`ing across
  bridge restarts. Heartbeats (1 Hz) let each side detect a dead peer. The CV
  loop never crashes because the socket is down.

## Event vocabulary

| Direction | Message | Meaning |
|---|---|---|
| bridge → add-in | `zoom {delta}` | continuous dolly; `delta>0` in, `<0` out |
| bridge → add-in | `gesture {name}` | discrete: `explode`, `assemble`, `zoom_in`, `zoom_out` |
| bridge → add-in | `heartbeat` | keep-alive / liveness |
| bridge → add-in | `hello` | handshake on connect |

Continuous zoom is streamed as small per-frame deltas (smooth), while
explode/assemble are debounced discrete events (fire once per gesture). See
`bridge/protocol.py` for the exact schema.

## Why not the alternatives

- **Single process inside Fusion** (host MediaPipe in the add-in): blocked by the
  three constraints above — dependency sandboxing, main-thread blocking, and the
  camera/GUI conflict. Not viable in practice.
- **Single external process that drives Fusion** (script Fusion from outside):
  Fusion has no robust out-of-process automation API for live viewport control;
  the supported extension surface is the in-process add-in. So the add-in has to
  exist, which lands you back at two processes.
- **REST/HTTP or gRPC instead of a raw socket:** more moving parts and heavier
  deps for a single-machine, single-client, low-rate stream. NDJSON over a TCP
  socket is the right amount of technology here.
