# AGENTS.md — Developer & AI Agent Guide

This document provides architecture context, design patterns, testing strategies, and operational guidelines for AI coding agents and developers working on this repository.

---

## 1. Project Overview

**Gravity Lab** is a real-time, gesture-controlled N-body gravity simulator that captures video from a webcam, tracks hands on GPU/CPU, simulates gravity with vectorized NumPy, and streams the output to a web browser.

### Key Capabilities
- **Hand tracking**: NVIDIA's ResNet-18 hand pose model (`resnet18-hand`), up to two hands. OpenCV DNN on the laptop (`opencv` backend), nvinfer (TensorRT) on the Nano. `mock` has no hands, for tests.
- **Physics**:
  - Symplectic (velocity Verlet) N-body engine with a fixed step. Do not add damping, speed caps or edge wrapping: they break energy conservation, which `smoke_test.py` checks.
  - Massive bodies attract everything; tracers are massless test particles.
  - Touching bodies merge inelastically (`resolve_collision()`): mass and momentum are conserved, kinetic energy is not, so each merge resets the drift baseline.
- **Gestures**: pinch to create, grab and throw; fist for a gravity well; two open palms for time scale. Every essential action must work with one hand.
- **Two runtimes, one `Lab`**:
  1. `main.py` (laptop): OpenCV capture, CPU tracking, Flask MJPEG.
  2. `ds_main.py` (Jetson Nano, in Docker): DeepStream pipeline, a probe that draws into each frame, `nvv4l2h264enc`, MediaMTX and WebRTC (WHEP).

---

## 2. Directory Layout

```
├── config.py              # Tunable constants
├── gravity_system.py      # N-body engine and presets
├── gesture_controller.py  # Hands -> actions on the simulation
├── lab.py                 # One session: simulation + gestures + drawing (both runtimes)
├── web.py                 # Flask routes (both runtimes)
├── templates/index.html   # The web page
├── main.py                # Laptop runtime
├── ds_main.py             # Nano runtime: the per-frame probe and start-up
├── ds_pipeline.py         # Its GStreamer pipeline
├── hand_tracker.py        # Hand features, naming; the laptop's tracker
├── hand_pose.py           # Hand model decoding, shared by both runtimes
├── opencv_hands.py        # Hand model on the CPU
├── model_files.py         # Model location, pinned download
├── smoke_test.py          # Headless checks
├── requirements.txt       # Same packages for the venv and the container
├── networks/              # Downloaded model and cached TensorRT engine (not in git)
├── docker/Dockerfile      # Nano image
├── deepstream/            # nvinfer and MediaMTX configuration
└── scripts/               # setup_laptop.sh; build.sh and run.sh (Nano only)
```

---

## 3. Development Guidelines & Constraints

### Compatibility & Platform Rules
- **Python 3.6 everywhere**: do not use newer syntax or packages.
- **DeepStream is for the Nano**: the x86 image is 11 GB, so do not build it on the laptop without asking.
- **Jetson Nano (L4T R32.7.x)**: CUDA 10.2, TensorRT 8.2.1, DeepStream 6.0.1.
  - CUDA, TensorRT and `libnvbufsurface` are mounted from the device when a container starts, so they (and `pyds`) cannot be imported during `docker build`.
  - `OPENBLAS_CORETYPE=ARMV8` must be set before NumPy 1.19.5 is imported.
  - The DeepStream base image has no OpenCV, so the pip wheel is used.
- `networks/*.engine` files only fit the GPU and TensorRT version that built them.

### Hand tracking
- The model numbers fingers tip to base; `decode_hands()` in [`hand_pose.py`](hand_pose.py) reorders them base to tip. Its finger vectors also point from tip to base.
- The input is the whole frame stretched, not padded, to 224x224. `hand_pose.py` and `deepstream/hand_pose.txt` must use the same normalisation (`smoke_test.py` checks).
- Hidden joints are NaN. Pass hands on in the format of `hand_features()` in [`hand_tracker.py`](hand_tracker.py), which contains no NaN.

### Testing & Verification
- Always test changes with [`smoke_test.py`](smoke_test.py):
  ```bash
  venv/bin/python smoke_test.py --backend mock --frames 60
  ```
- Smoke test runs headlessly without camera hardware or display servers.

---

## 4. Operational Commands

### Running Locally (x86 / PC)
```bash
scripts/setup_laptop.sh   # first time only
venv/bin/python main.py
# Open http://localhost:5000
```

### Running on the Jetson Nano
```bash
scripts/build.sh          # first time only
scripts/run.sh
# Open http://<nano-ip>:5000
```
