# Gravity Lab container for the Jetson Nano (L4T R32.7.x, JetPack 4.6.x):
# Ubuntu 18.04, Python 3.6, DeepStream 6.0.1, pyds 1.1.1.
#
# CUDA, cuDNN and TensorRT are not in the image. The Nano's NVIDIA container
# runtime mounts the device's own copies when the container starts.
#
# The same file also builds for an x86 PC with an NVIDIA GPU (an 11 GB image):
#   --build-arg BASE_IMAGE=nvcr.io/nvidia/deepstream:6.0.1-base
ARG BASE_IMAGE=nvcr.io/nvidia/deepstream-l4t:6.0.1-base
FROM ${BASE_IMAGE}

ARG PYDS_VERSION=1.1.1
ARG MEDIAMTX_VERSION=v1.9.0

# NVIDIA rotated its CUDA apt signing key in 2022, so the image's own CUDA
# repository entries no longer verify. Nothing below needs them.
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia-ml*.list && \
    apt-get update -qq && \
    apt-get install -y --no-install-recommends \
      python3-pip python3-gi python3-gst-1.0 \
      gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
      gstreamer1.0-plugins-ugly gstreamer1.0-rtsp \
      gstreamer1.0-libav libgl1 curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Python packages: the same requirements.txt as the laptop venv. DeepStream
# images ship no OpenCV, so the pip wheel cannot clash with a system one.
COPY requirements.txt /tmp/requirements.txt
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN python3 -m pip install --no-cache-dir --upgrade "pip<22" "setuptools<60" wheel
RUN python3 -m pip install --no-cache-dir --only-binary :all: -r /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir "https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v${PYDS_VERSION}/pyds-${PYDS_VERSION}-py3-none-linux_$(uname -m).whl"

# NumPy 1.19.5 misdetects the Nano's Cortex-A57 and crashes with "Illegal
# instruction" unless the core type is set. Harmless on x86.
ENV OPENBLAS_CORETYPE=ARMV8 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# pyds links against the shared Python library, which is a separate package.
# The imports make a broken install fail here, not on the first run. pyds itself
# cannot be tested here: it needs libraries the Nano mounts only at run time.
RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends libpython3.6 && \
    rm -rf /var/lib/apt/lists/* && \
    python3 -c "import cv2, numpy, flask, gi"

# MediaMTX turns the RTSP stream into WebRTC for the browser.
RUN case "$(uname -m)" in x86_64) arch=amd64 ;; aarch64) arch=arm64v8 ;; esac && \
    curl -fsSL --retry 5 "https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VERSION}/mediamtx_${MEDIAMTX_VERSION}_linux_${arch}.tar.gz" \
      | tar -xz -C /usr/local/bin mediamtx

WORKDIR /app
CMD ["python3", "ds_main.py"]
