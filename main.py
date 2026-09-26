# ─────────────────────────────────────────
#  main.py  —  Browser-streaming render loop
#  Replaces cv2.imshow with Flask MJPEG stream
# ─────────────────────────────────────────

import cv2
import numpy as np
import os
import time
import threading
import queue
from flask import Flask, Response, render_template_string

from config import (
    WIDTH,
    HEIGHT,
    FPS,
    TRAIL_ALPHA,
    GRAVITY_STRONG,
    GRAVITY_ZERO,
    GRAVITY_ANTI,
)
from hand_tracker import HandTracker
from particle_system import ParticleSystem


app = Flask(__name__)

_frame_queue: queue.Queue = queue.Queue(maxsize=1)
_reset_canvas  = threading.Event()
_status_msg    = "Connecting..."   # shown on placeholder frame


# ── Placeholder frame (shown until camera is ready) ───────────
def _make_placeholder(msg="Connecting..."):
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.putText(img, msg, (WIDTH // 2 - 120, HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 200), 2)
    _, jpeg = cv2.imencode(".jpg", img)
    return jpeg.tobytes()


_PLACEHOLDER = _make_placeholder("Connecting...")


# ── HUD helper ────────────────────────────
def draw_hud(frame, ps, left, right, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)
    cv2.putText(frame, f"Particles: {ps.active_n}", (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)

    mode_names = {0: "FREEZE", 1: "WIND", 2: "ORBITAL",
                  3: "CHAOS",  4: "WAVE", 5: "BOIDS"}
    cv2.putText(frame, f"Mode: {mode_names.get(ps.motion_mode,'?')}",
                (w // 2 - 60, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 100), 1)

    if ps.two_hand_mode:
        cv2.putText(frame, f"[{ps.two_hand_mode.upper()}]", (w // 2 - 60, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1)

    palette_names = {1: "Mono", 2: "Fire", 3: "Ocean", 4: "Aurora", 5: "Rainbow"}
    cv2.putText(frame, f"Palette: {palette_names.get(ps.palette_id,'?')}",
                (w - 180, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 180, 255), 1)

    g_map = {GRAVITY_STRONG: "Strong", GRAVITY_ZERO: "Zero", GRAVITY_ANTI: "Anti"}
    cv2.putText(frame, f"Gravity: {g_map.get(ps.gravity, str(ps.gravity))}",
                (w - 180, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 180, 255), 1)

    if left:
        lx, ly = left["palm_px"]
        cv2.putText(frame, "L", (lx - 10, ly - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 2)
    if right:
        rx, ry = right["palm_px"]
        cv2.putText(frame, "R", (rx - 10, ry - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 180, 255), 2)


def _push_frame(data: bytes):
    """Drop oldest frame and push new one — never blocks."""
    try:
        _frame_queue.put_nowait(data)
    except queue.Full:
        try:
            _frame_queue.get_nowait()
        except queue.Empty:
            pass
        _frame_queue.put_nowait(data)


# ── Capture + simulation thread ───────────
def _capture_loop():
    global _status_msg, _PLACEHOLDER

    # ── Camera ───────────────────────────
    _status_msg = "Opening camera..."
    _PLACEHOLDER = _make_placeholder(_status_msg)
    cam_device = os.environ.get("CAMERA_DEVICE", "0")
    cam_id = int(cam_device) if cam_device.isdigit() else cam_device
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened() and cam_id != 0:
        # Fallback to index 0 if specified path failed
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        _status_msg = "ERROR: Camera open failed"
        _PLACEHOLDER = _make_placeholder(_status_msg)
        print(f"[ERROR] {_status_msg}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    # ── Hand tracker ─────────────────────
    _status_msg = "Loading hand tracker..."
    _PLACEHOLDER = _make_placeholder(_status_msg)
    try:
        tracker = HandTracker()
    except Exception as exc:
        _status_msg = f"ERROR: HandTracker: {exc}"
        _PLACEHOLDER = _make_placeholder(_status_msg)
        print(f"[ERROR] {_status_msg}")
        cap.release()
        return

    ps     = ParticleSystem()
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    prev_t = time.time()
    _status_msg = "Running"
    print("[INFO] Stream live — open http://localhost:5000")

    while True:
        if _reset_canvas.is_set():
            canvas[:] = 0
            _reset_canvas.clear()

        ret, frame = cap.read()
        if not ret:
            _status_msg = "ERROR: Camera read failed"
            _PLACEHOLDER = _make_placeholder(_status_msg)
            print(f"[ERROR] {_status_msg}")
            break

        frame = cv2.flip(frame, 1)

        hands = tracker.process(frame)
        left  = hands["left"]
        right = hands["right"]

        ps.apply_left_hand(left)
        ps.apply_right_hand(right)
        ps.apply_two_hand(left, right)
        ps.update()

        fade = np.full_like(canvas, 0)
        cv2.addWeighted(canvas, 1 - TRAIL_ALPHA / 255,
                        fade, TRAIL_ALPHA / 255, 0, canvas)

        for x, y, color, size in ps.get_draw_data():
            if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                cv2.circle(canvas, (x, y), size, color, -1)

        output = cv2.addWeighted(frame, 0.3, canvas, 0.85, 0)

        now = time.time()
        fps = 1.0 / max(now - prev_t, 1e-6)
        prev_t = now
        draw_hud(output, ps, left, right, fps)

        ok, jpeg = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            _push_frame(jpeg.tobytes())

    tracker.release()
    cap.release()


# ── MJPEG generator ───────────────────────
def _generate_mjpeg():
    """Always yields something — placeholder until real frames arrive."""
    def _pack(data: bytes):
        return (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + data + b"\r\n")

    while True:
        try:
            frame_bytes = _frame_queue.get(timeout=0.5)
            yield _pack(frame_bytes)
        except queue.Empty:
            # Queue empty = still loading or error — send placeholder so
            # browser gets bytes and shows the image instead of alt text
            yield _pack(_PLACEHOLDER)


# ── HTML ──────────────────────────────────
_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Particle Simulator</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    background: #0a0a0f; color: #e0e0ff;
    font-family: 'Segoe UI', monospace;
    display: flex; flex-direction: column; align-items: center;
    min-height: 100vh; padding: 20px;
  }
  h1 { font-size: 1.3rem; letter-spacing: 3px; text-transform: uppercase;
       color: #b4acff; margin-bottom: 16px; }
  #stream-wrapper {
    border: 1px solid #2a2a4a; border-radius: 8px; overflow: hidden;
    box-shadow: 0 0 40px rgba(100,80,255,0.2);
  }
  #stream { display: block; width: 640px; height: 360px; background: #000; }
  #controls { display: flex; gap: 12px; margin-top: 14px; }
  button {
    background: #1a1a2e; border: 1px solid #3a3a6a; color: #b4acff;
    padding: 8px 20px; border-radius: 6px; cursor: pointer;
    font-size: 0.85rem; letter-spacing: 1px;
    transition: background .15s, border-color .15s;
  }
  button:hover { background: #2a2a4e; border-color: #7a6aff; }
  #status { margin-top: 10px; font-size: 0.75rem; color: #5a5a8a; }
  #hint { margin-top: 16px; font-size: 0.78rem; color: #4a4a7a;
          text-align: center; max-width: 640px; line-height: 1.8; }
</style>
</head>
<body>
<h1>Particle Simulator</h1>
<div id="stream-wrapper">
  <img id="stream" src="/video_feed" alt="">
</div>
<div id="controls">
  <button onclick="resetCanvas()">Reset Canvas</button>
</div>
<div id="status">Loading...</div>
<div id="hint">
  <b>Left hand</b>: Y = particle count | X = size | Fingers = palette | Pinch = point-spawn<br>
  <b>Right hand</b>: Y = gravity | X = attract/repel | Fingers = motion mode | Tilt = vortex<br>
  <b>Both hands</b>: Close = implosion | Far = bigbang | Mid = orbit
</div>
<script>
  function resetCanvas() {
    fetch('/reset').then(r => r.text()).then(t => {
      document.getElementById('status').textContent = t;
      setTimeout(() => document.getElementById('status').textContent = 'Running', 2000);
    });
  }
  // Poll status endpoint
  setInterval(() => {
    fetch('/status').then(r => r.text()).then(t => {
      document.getElementById('status').textContent = t;
    });
  }, 1500);
</script>
</body>
</html>
"""


# ── Routes ────────────────────────────────
@app.route("/")
def index():
    return render_template_string(_HTML)

@app.route("/video_feed")
def video_feed():
    return Response(_generate_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/reset")
def reset():
    _reset_canvas.set()
    return "Canvas reset."

@app.route("/status")
def status():
    return _status_msg

@app.route("/ping")
def ping():
    return str(int(time.time()))


# ── Entry point ───────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=_capture_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5000, threaded=True)
