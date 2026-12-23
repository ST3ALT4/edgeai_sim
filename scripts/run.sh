#!/bin/bash
# Runs Gravity Lab in its container on the Jetson Nano.
#
#   scripts/run.sh                 DeepStream mode (GPU, WebRTC)
#   MODE=cpu scripts/run.sh        CPU mode (OpenCV, MJPEG) in the same image
#   CAMERA_DEVICE=/dev/video1 scripts/run.sh
#   CAMERA_DEVICE=/path/video.avi scripts/run.sh   (a file instead of a camera)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-gravity-lab}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
MODE="${MODE:-deepstream}"
PORT="${PORT:-5000}"

log() { echo "[run] $*"; }

if [[ "$(uname -m)" != "aarch64" ]]; then
  log "This is for the Jetson Nano. On a laptop, run: venv/bin/python main.py" >&2
  exit 1
fi

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  log "Image '$IMAGE_NAME' not found. Building first..."
  "$SCRIPT_DIR/build.sh"
fi

# The nvidia runtime mounts the Nano's own CUDA, TensorRT and encoder libraries.
ARGS=(--rm --runtime nvidia --network host --ipc host -e PORT="$PORT" -e CAMERA_DEVICE="$CAMERA_DEVICE")
[[ -t 0 ]] && ARGS+=(-it)

# Camera device, or a video file mounted read-only at the same path.
if [[ "$CAMERA_DEVICE" == /dev/* ]]; then
  [[ -e "$CAMERA_DEVICE" ]] || { log "Camera $CAMERA_DEVICE not found" >&2; exit 1; }
  ARGS+=(--device "$CAMERA_DEVICE")
else
  [[ -f "$CAMERA_DEVICE" ]] || { log "Video file $CAMERA_DEVICE not found" >&2; exit 1; }
  ARGS+=(-v "$CAMERA_DEVICE:$CAMERA_DEVICE:ro")
fi

case "$MODE" in
  deepstream) COMMAND=(python3 ds_main.py) ;;
  cpu)        COMMAND=(python3 main.py) ;;
  *) log "MODE must be deepstream or cpu" >&2; exit 1 ;;
esac

log "Mode: $MODE   Camera: $CAMERA_DEVICE"
log "Open http://$(hostname -I 2>/dev/null | awk '{print $1}'):$PORT"
exec docker run "${ARGS[@]}" -v "$PROJECT_DIR":/app "$IMAGE_NAME" "${COMMAND[@]}"
