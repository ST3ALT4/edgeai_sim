#!/bin/bash
# Builds the Gravity Lab DeepStream image. Run this on the Jetson Nano.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_NAME="${IMAGE_NAME:-gravity-lab}"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "[build] This image is for the Jetson Nano. On a laptop, run: venv/bin/python main.py" >&2
  exit 1
fi

docker build -t "$IMAGE_NAME" -f "$PROJECT_DIR/docker/Dockerfile" "$PROJECT_DIR"
echo "[build] Done. Run: scripts/run.sh"
