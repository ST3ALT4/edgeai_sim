#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
#  run_deepstream_pipeline.sh
#  Captures USB Camera -> NVMM GPU buffer -> Hardware H.264 (NVENC)
#  Publishes to local MediaMTX RTSP endpoint (rtsp://localhost:8554/live)
# ──────────────────────────────────────────────────────────────
set -euo pipefail

CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
RTSP_URL="${RTSP_URL:-rtsp://127.0.0.1:8554/live}"
WIDTH="${WIDTH:-640}"
HEIGHT="${HEIGHT:-360}"
FPS="${FPS:-30}"
BITRATE="${BITRATE:-2000000}"

echo "=========================================================="
echo " Starting Hardware-Accelerated DeepStream Pipeline"
echo " Camera : $CAMERA_DEVICE"
echo " Target : $RTSP_URL"
echo " Format : ${WIDTH}x${HEIGHT} @ ${FPS}fps (Bitrate: ${BITRATE} bps)"
echo "=========================================================="

if [[ ! -e "$CAMERA_DEVICE" ]]; then
  echo "[ERROR] Camera device $CAMERA_DEVICE not found." >&2
  exit 1
fi

# GStreamer hardware-accelerated pipeline on Jetson
gst-launch-1.0 -e \
  v4l2src device="$CAMERA_DEVICE" ! \
  "video/x-raw, width=(int)$WIDTH, height=(int)$HEIGHT, framerate=(fraction)$FPS/1" ! \
  nvvidconv ! \
  "video/x-raw(memory:NVMM), format=(string)NV12" ! \
  nvvidconv ! \
  "video/x-raw(memory:NVMM), format=(string)I420" ! \
  nvv4l2h264enc bitrate="$BITRATE" iframeinterval=30 preset-level=1 insert-sps-pps=true ! \
  "video/x-h264, profile=(string)Baseline" ! \
  h264parse ! \
  rtspclientsink location="$RTSP_URL" protocols=tcp
