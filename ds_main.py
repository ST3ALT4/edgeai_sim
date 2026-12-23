# ─────────────────────────────────────────
#  ds_main.py  —  GPU mode: DeepStream pipeline, H.264 over WebRTC
#
#  Made for the Jetson Nano (DeepStream 6.0.1, Python 3.6). It also runs on a PC
#  with an NVIDIA GPU, for testing; laptops normally use main.py instead.
#
#    camera ─ palm detector ─ [probe: landmarks, gestures, physics, drawing]
#      ─ H.264 encoder ─ MediaMTX ─ WebRTC ─ browser
#
#  ds_pipeline.py describes the GStreamer pipeline. The probe here draws
#  straight into each frame, so the browser receives the finished simulation.
# ─────────────────────────────────────────

import ctypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback

import cv2
import numpy as np

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

import pyds  # noqa: E402

from config import HEIGHT, WIDTH  # noqa: E402
from ds_pipeline import build_pipeline, choose_encoder  # noqa: E402
from hand_models import HandFollower, decode_palms  # noqa: E402
from hand_tracker import HandNamer, hands_from_landmarks  # noqa: E402
from lab import Lab  # noqa: E402
from model_files import PALM_MODEL, ensure  # noqa: E402
from opencv_hands import OpenCVLandmarkModel  # noqa: E402
from web import create_app  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "5000"))
MAX_HANDS = 2
OPENCV_THREADS = 4


def _layer_array(layer):
    """An nvinfer output layer as a flat float32 numpy array (no copy)."""
    pointer = ctypes.cast(pyds.get_ptr(layer.buffer), ctypes.POINTER(ctypes.c_float))
    return np.ctypeslib.as_array(pointer, shape=(layer.dims.numElements,))


def _palm_outputs(frame_meta):
    """The palm detector's (raw boxes, logits) for one frame, or None."""
    item = frame_meta.frame_user_meta_list
    while item is not None:
        user_meta = pyds.NvDsUserMeta.cast(item.data)
        if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
            tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)
            layers = [_layer_array(pyds.get_nvds_LayerInfo(tensor_meta, i))
                      for i in range(tensor_meta.num_output_layers)]
            # Tell the outputs apart by size: 2016x18 boxes, 2016x1 scores.
            layers.sort(key=len)
            return layers[1].reshape(-1, 18), layers[0]
        item = item.next
    return None


def load_landmark_model():
    """TensorRT on the GPU, or OpenCV on the CPU if that is unavailable."""
    try:
        from trt_landmarks import TensorRTLandmarkModel
        model = TensorRTLandmarkModel()
        print("[INFO] Hand landmarks: TensorRT (GPU)")
        return model
    except Exception as exc:
        print("[WARN] TensorRT landmarks unavailable ({}); using the CPU.".format(exc))
        return OpenCVLandmarkModel()


class PerfLog:
    """Prints speed and tracking figures every few seconds."""

    INTERVAL = 5.0

    def __init__(self):
        self._reset()

    def _reset(self):
        self._start = time.time()
        self._frames = self._busy = self._palms = self._hands = 0

    def add(self, seconds, palms, hands):
        self._frames += 1
        self._busy += seconds
        self._palms += palms
        self._hands += hands
        elapsed = time.time() - self._start
        if elapsed >= self.INTERVAL:
            n = float(self._frames)
            print("[PERF] {:.1f} FPS, {:.1f} ms per frame in the probe,"
                  " {:.2f} palms detected, {:.2f} hands tracked".format(
                      n / elapsed, self._busy / n * 1000, self._palms / n, self._hands / n))
            self._reset()


class FrameProcessor:
    """The probe: everything that happens to each frame after inference."""

    def __init__(self, lab, landmark_model, on_error):
        self.lab = lab
        self.on_error = on_error
        self.follower = HandFollower(landmark_model, MAX_HANDS)
        self.namer = HandNamer()
        self.perf = PerfLog()

    def __call__(self, pad, info):
        buffer = info.get_buffer()
        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
        item = batch_meta.frame_meta_list
        try:
            if item is not None:
                self._process(buffer, pyds.NvDsFrameMeta.cast(item.data))
        except Exception:
            # GStreamer would ignore the exception and carry on with every frame.
            traceback.print_exc()
            self.on_error()
            return Gst.PadProbeReturn.REMOVE
        return Gst.PadProbeReturn.OK

    def _process(self, buffer, frame_meta):
        started = time.time()
        rgba = pyds.get_nvds_buf_surface(hash(buffer), frame_meta.batch_id)
        frame = cv2.cvtColor(np.asarray(rgba), cv2.COLOR_RGBA2BGR)

        outputs = _palm_outputs(frame_meta)
        palms = [] if outputs is None else decode_palms(
            outputs[0], outputs[1], WIDTH, HEIGHT, MAX_HANDS)
        landmarks = self.follower.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), palms)
        hands = hands_from_landmarks(landmarks, self.namer, frame)
        self.lab.step(frame, hands)
        rgba[:, :, :3] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.perf.add(time.time() - started, len(palms), len(landmarks))


def start_mediamtx():
    """Start MediaMTX and wait until it accepts RTSP connections."""
    binary = shutil.which("mediamtx") or "/usr/local/bin/mediamtx"
    process = subprocess.Popen([binary, os.path.join(HERE, "deepstream", "mediamtx.yml")])
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", 8554), timeout=0.2).close()
            return process
        except OSError:
            if process.poll() is not None:
                raise RuntimeError("MediaMTX exited with code {}".format(process.returncode))
            time.sleep(0.1)
    raise RuntimeError("MediaMTX did not start")


def main():
    # OpenCV defaults to one thread per core; on a many-core PC they mostly spin.
    cv2.setNumThreads(OPENCV_THREADS)
    Gst.init(None)
    ensure(PALM_MODEL)
    landmark_model = load_landmark_model()
    lab = Lab("deepstream")
    mediamtx = start_mediamtx()

    encoder_name, encoder = choose_encoder()
    print("[INFO] H.264 encoder: {}".format(encoder_name))
    pipeline = build_pipeline(encoder)
    loop = GLib.MainLoop()
    exit_code = [0]

    def on_probe_error():
        exit_code[0] = 1
        loop.quit()

    pipeline.get_by_name("draw").get_static_pad("src").add_probe(
        Gst.PadProbeType.BUFFER, FrameProcessor(lab, landmark_model, on_probe_error))

    def on_message(bus, message):
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            print("[ERROR] {}: {}\n{}".format(message.src.get_name(), error.message, debug))
            exit_code[0] = 1
            loop.quit()
        elif message.type == Gst.MessageType.EOS:
            print("[INFO] End of stream")
            loop.quit()

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", on_message)

    app = create_app(lab, "webrtc")
    threading.Thread(target=lambda: app.run(host="0.0.0.0", port=PORT, threaded=True),
                     daemon=True).start()

    print("[INFO] Building TensorRT engines on first run can take minutes (Nano: ~5).")
    pipeline.set_state(Gst.State.PLAYING)
    print("[INFO] Open http://localhost:{}".format(PORT))
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.set_state(Gst.State.NULL)
        mediamtx.terminate()
    sys.exit(exit_code[0])


if __name__ == "__main__":
    main()
