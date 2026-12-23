#!/bin/bash
# Creates ./venv with Python 3.6.9, the version L4T R32.7.x ships on the Jetson
# Nano. uv has no 3.6 builds, so Python itself comes from conda-forge.
set -euo pipefail

PYTHON_VERSION="3.6.9"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$PROJECT_DIR/venv"

if [[ -e "$VENV" ]]; then
  echo "[setup] $VENV already exists. Delete it first to recreate it." >&2
  exit 1
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "[setup] Fetching micromamba (temporary) ..."
curl -fsSL "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64" \
  -o "$TMP/micromamba"
chmod +x "$TMP/micromamba"

echo "[setup] Installing Python $PYTHON_VERSION into $VENV ..."
MAMBA_ROOT_PREFIX="$TMP/root" "$TMP/micromamba" create -y -q \
  -p "$VENV" --override-channels -c conda-forge "python=$PYTHON_VERSION" pip

echo "[setup] Installing packages ..."
"$VENV/bin/python" -m pip install --only-binary :all: -r "$PROJECT_DIR/requirements.txt"

echo "[setup] Done. Run: venv/bin/python main.py"
