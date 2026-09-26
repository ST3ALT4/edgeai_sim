#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
#  setup_and_run.sh  —  DeepStream -> MediaMTX -> WebRTC Launcher
# ──────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEDIAMTX_BIN="$SCRIPT_DIR/mediamtx"
MEDIAMTX_VER="v1.9.0"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"

# ── 1. Download MediaMTX for ARM64 if not already present ──────
if [[ ! -f "$MEDIAMTX_BIN" ]]; then
  echo "[INFO] Downloading MediaMTX $MEDIAMTX_VER for Linux ARM64..."
  ARCH=$(uname -m)
  if [[ "$ARCH" == "aarch64" || "$ARCH" == "arm64" ]]; then
    DOWNLOAD_URL="https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VER}/mediamtx_${MEDIAMTX_VER}_linux_arm64v8.tar.gz"
  else
    DOWNLOAD_URL="https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VER}/mediamtx_${MEDIAMTX_VER}_linux_amd64.tar.gz"
  fi

  curl -sSL "$DOWNLOAD_URL" | tar -xz -C "$SCRIPT_DIR" mediamtx
  chmod +x "$MEDIAMTX_BIN"
  echo "[INFO] MediaMTX ready."
fi

# ── Cleanup on exit ───────────────────────────────────────────
cleanup() {
  echo ""
  echo "[INFO] Stopping all services..."
  kill $(jobs -p) 2>/dev/null || true
  wait 2>/dev/null || true
  echo "[INFO] All services stopped."
}
trap cleanup EXIT INT TERM

# ── 2. Start MediaMTX in background ───────────────────────────
echo "[INFO] Starting MediaMTX WebRTC Gateway..."
"$MEDIAMTX_BIN" "$SCRIPT_DIR/mediamtx.yml" &
MEDIAMTX_PID=$!
sleep 1

# ── 3. Start Web UI HTTP Server ───────────────────────────────
echo "[INFO] Serving WebRTC Web Player at http://0.0.0.0:8080"
python3 -m http.server 8080 --directory "$SCRIPT_DIR/web" &
HTTP_PID=$!

IP_ADDR=$(hostname -I 2>/dev/null | awk '{print $1}' || echo "localhost")
echo "=========================================================="
echo "  DeepStream WebRTC Stream Ready!"
echo "  Open in your browser: http://${IP_ADDR}:8080"
echo "=========================================================="

# ── 4. Start Hardware-Accelerated DeepStream Pipeline ─────────
"$SCRIPT_DIR/run_deepstream_pipeline.sh"
