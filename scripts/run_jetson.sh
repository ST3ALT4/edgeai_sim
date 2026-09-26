#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$DEFAULT_PROJECT_DIR}"
IMAGE_NAME="${IMAGE_NAME:-particle-sim}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
HAND_BACKEND="${HAND_BACKEND:-auto}"

log() { echo "[run] $*"; }

# ── Auto-build if image doesn't exist ──
if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  log "Image '$IMAGE_NAME' not found. Building first..."
  "$SCRIPT_DIR/build_jetson.sh"
fi

# ── Camera device ──
DEVICE_ARGS=()
if [[ -e "$CAMERA_DEVICE" ]]; then
  DEVICE_ARGS=(--device "$CAMERA_DEVICE")
  log "Camera: $CAMERA_DEVICE"
else
  log "⚠ Camera $CAMERA_DEVICE not found (continuing without it)"
fi

log "Backend: $HAND_BACKEND"
log "Starting Particle Simulator — open http://$(hostname -I | awk '{print $1}'):5000 in your browser"

exec docker run --rm -it --runtime nvidia --network host --ipc host \
  ${DEVICE_ARGS[@]+"${DEVICE_ARGS[@]}"} \
  -e CAMERA_DEVICE="$CAMERA_DEVICE" \
  -e HAND_BACKEND="$HAND_BACKEND" \
  -e PYTHONIOENCODING="utf-8" \
  -v "$PROJECT_DIR":/workspace/Particle_SIMULATOR \
  "$IMAGE_NAME" \
  bash -lc 'cd /workspace/Particle_SIMULATOR && exec python3 main.py'
