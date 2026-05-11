#!/bin/bash
set -e

IMAGE_NAME="particle-sim"
BASE_IMAGE="dustynv/jetson-inference:r32.7.1"

echo "[build] Building $IMAGE_NAME from $BASE_IMAGE ..."

docker build \
  --build-arg BASE_IMAGE=$BASE_IMAGE \
  -t $IMAGE_NAME \
  -f Dockerfile.jetson \
  .

echo "[build] Build complete"
