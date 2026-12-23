# ─────────────────────────────────────────
#  ds_pipeline.py  —  The DeepStream (GStreamer) pipeline for ds_main.py
#
#    camera ─ mirror ─ nvstreammux ─ nvinfer (palm detector, TensorRT)
#      ─ RGBA ─ "draw" (ds_main.py attaches its probe here)
#      ─ nvv4l2h264enc (hardware) ─ RTSP ─ MediaMTX
# ─────────────────────────────────────────

import os
import platform
import subprocess

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

import pyds  # noqa: E402

from config import FPS, HEIGHT, WIDTH  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA = os.environ.get("CAMERA_DEVICE", "/dev/video0")
BITRATE = int(os.environ.get("BITRATE", "4000000"))
RTSP_URL = "rtsp://127.0.0.1:8554/lab"
IS_JETSON = platform.machine() == "aarch64"


def _source_description():
    """GStreamer source: a V4L2 webcam, or a video file for testing."""
    caps = "width={},height={}".format(WIDTH, HEIGHT)
    if CAMERA.startswith("/dev/"):
        # MJPEG is how most webcams deliver 640x360 at 30 FPS.
        return ("v4l2src device={} ! image/jpeg,{},framerate={}/1 ! jpegdec ! videoconvert"
                .format(CAMERA, caps, FPS))
    # decodebin may output CPU or GPU memory; the mirror element accepts both.
    # sync=true plays it at normal speed rather than as fast as possible.
    return "filesrc location={} ! decodebin ! identity sync=true".format(CAMERA)


def _hardware_encoder():
    # Baseline profile (no B-frames) is what browsers decode over WebRTC.
    return ("video/x-raw(memory:NVMM),format=I420"
            " ! nvv4l2h264enc profile=0 bitrate={} iframeinterval={}".format(BITRATE, FPS))


def _software_encoder():
    return ("video/x-raw,format=I420 ! x264enc tune=zerolatency speed-preset=veryfast"
            " bitrate={} key-int-max={} ! video/x-h264,profile=constrained-baseline"
            .format(BITRATE // 1000, FPS))


def _encoder_works(encoder):
    """Encode a few synthetic frames, in a separate process so it cannot hang us."""
    command = ("gst-launch-1.0 -q videotestsrc num-buffers=10 ! video/x-raw,width={},height={}"
               " ! nvvideoconvert ! {} ! fakesink".format(WIDTH, HEIGHT, encoder))
    try:
        return subprocess.call(
            [part for part in command.split(" ") if part],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15) == 0
    except subprocess.TimeoutExpired:
        return False


def choose_encoder():
    """Return (name, GStreamer description), preferring hardware.

    The Nano should always get hardware. DeepStream 6.0.1's encoder plugin does
    not work with newer PC drivers, so test it rather than assume.
    """
    hardware = _hardware_encoder()
    if _encoder_works(hardware):
        return "hardware", hardware
    print("[WARN] Hardware H.264 encoder unavailable; using x264 on the CPU.")
    return "software", _software_encoder()


def build_pipeline(encoder):
    description = " ! ".join([
        _source_description(),
        # flip-method=4 mirrors the image, so moving right moves right.
        "nvvideoconvert flip-method=4 name=mirror",
        "video/x-raw(memory:NVMM),format=NV12,width={},height={}".format(WIDTH, HEIGHT),
        "mux.sink_0 nvstreammux name=mux batch-size=1 width={} height={} live-source=1"
        " batched-push-timeout=40000".format(WIDTH, HEIGHT),
        "nvinfer name=palm config-file-path={}".format(
            os.path.join(HERE, "deepstream", "palm_detector.txt")),
        "nvvideoconvert name=to_rgba",
        "video/x-raw(memory:NVMM),format=RGBA",
        "identity name=draw",
        "nvvideoconvert name=to_i420",
        encoder,
        # Repeat SPS/PPS before every keyframe, so late joiners can decode.
        # (The Nano's encoder has insert-sps-pps for this; the PC's does not.)
        "h264parse config-interval=-1",
        "rtspclientsink location={} protocols=tcp".format(RTSP_URL),
    ])
    pipeline = Gst.parse_launch(description)
    if not IS_JETSON:
        # On a PC the probe reads frames from the CPU: use CUDA unified memory.
        unified = int(pyds.NVBUF_MEM_CUDA_UNIFIED)
        for name in ("mirror", "mux", "to_rgba", "to_i420"):
            pipeline.get_by_name(name).set_property("nvbuf-memory-type", unified)
    return pipeline
