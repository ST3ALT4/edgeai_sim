# ─────────────────────────────────────────
#  main.py  —  Laptop version: OpenCV capture, MJPEG to the browser
#
#  Needs no GPU. ds_main.py is the Jetson Nano (DeepStream) version of the same
#  app; both share lab.py, hand_models.py and web.py.
# ─────────────────────────────────────────

import os
import threading

import cv2
import numpy as np

from config import FPS, HEIGHT, WIDTH
from hand_tracker import HandTracker
from lab import Lab
from web import create_app

PORT = int(os.environ.get("PORT", "5000"))


class LatestFrame:
    """The newest JPEG, for any number of viewers. Slow viewers skip frames."""

    def __init__(self):
        self._changed = threading.Condition()
        self._jpeg = None
        self._number = 0

    def put(self, jpeg):
        with self._changed:
            self._jpeg = jpeg
            self._number += 1
            self._changed.notify_all()

    def wait_newer(self, number, timeout):
        """Return (jpeg, its number) once newer than number, or None."""
        with self._changed:
            if self._changed.wait_for(lambda: self._number > number, timeout):
                return self._jpeg, self._number
            return None


_latest = LatestFrame()
_status = {"message": "Starting..."}


def _placeholder_jpeg(message):
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    cv2.putText(img, message, ((WIDTH - size[0]) // 2, HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 140, 140), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _open_camera():
    device = os.environ.get("CAMERA_DEVICE", "0")
    cap = cv2.VideoCapture(int(device) if device.isdigit() else device)
    if not cap.isOpened():
        # No fallback to another camera: a wrong setting should be visible.
        raise RuntimeError("cannot open camera '{}' (set CAMERA_DEVICE)".format(device))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    return cap


def _fail(message):
    _status["message"] = "ERROR: {}".format(message)
    print("[ERROR]", message)


def _capture_loop(lab, tracker):
    try:
        cap = _open_camera()
    except RuntimeError as exc:
        return _fail(exc)
    print("[INFO] Stream live — open http://localhost:{}".format(PORT))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Cameras may ignore the requested size; the simulation cannot.
        if frame.shape[:2] != (HEIGHT, WIDTH):
            frame = cv2.resize(frame, (WIDTH, HEIGHT))
        frame = cv2.flip(frame, 1)   # mirror, so moving right moves right

        lab.step(frame, tracker.process(frame))
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            _latest.put(jpeg.tobytes())

    cap.release()
    _fail("camera read failed")


def _mjpeg_stream():
    """Always yields something: a placeholder while no frames arrive."""
    number = 0
    while True:
        newer = _latest.wait_newer(number, timeout=0.5)
        if newer is None:
            jpeg = _placeholder_jpeg(_status["message"])
        else:
            jpeg, number = newer
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


def main():
    tracker = HandTracker()
    lab = Lab(tracker.backend_name)
    threading.Thread(target=_capture_loop, args=(lab, tracker), daemon=True).start()
    app = create_app(lab, "mjpeg", mjpeg_stream=_mjpeg_stream)
    app.run(host="0.0.0.0", port=PORT, threaded=True)


if __name__ == "__main__":
    main()
