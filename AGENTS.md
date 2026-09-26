# AGENTS.md — Developer & AI Agent Guide

This document provides architecture context, design patterns, testing strategies, and operational guidelines for AI coding agents and developers working on this repository.

---

## 1. Project Overview

The **Particle Simulator** is a real-time, gesture-controlled physics simulation that captures video from a webcam, performs hand tracking and gesture recognition on GPU/CPU, simulates interactive physics particles using vectorized NumPy, and streams the output to a web browser.

### Key Capabilities
- **Multi-Backend Hand Tracking**:
  - `jetson`: NVIDIA Jetson TensorRT `resnet18-hand` poseNet via `jetson-inference` (CUDA zero-copy).
  - `mediapipe`: Google MediaPipe Hand Landmarker (Float16) for x86/PC.
  - `mock`: Synthetic landmark generation for headless smoke testing and CI.
- **Physics & Particle Simulation**:
  - Fully vectorized 2D physics engine handling gravity, vortex rotation, point/area spawning, and dual-hand interactions (implosion, big bang, orbit).
- **Dual Web Streaming Pipelines**:
  1. **Flask MJPEG**: Zero-dependency multipart HTTP streaming on port `5000` via `<img src="/video_feed">`.
  2. **NVIDIA DeepStream + WebRTC**: Zero-copy hardware H.264 encoding (`nvv4l2h264enc`) via MediaMTX and WHEP on port `8080`.

---

## 2. Directory Layout

```
├── config.py                 # Tunable constants, thresholds, palettes, and backend configs
├── main.py                   # Flask MJPEG application & capture loop
├── hand_tracker.py           # Backend abstraction (Jetson, MediaPipe, Mock)
├── particle_system.py        # Vectorized NumPy physics engine
├── smoke_test.py             # Headless verification script
├── Dockerfile.jetson         # L4T R32.7.1 Docker environment for Jetson Nano
├── requirements.txt          # x86/PC pip dependencies (OpenCV, MediaPipe, NumPy, Flask)
├── requirements.jetson.txt   # Jetson pip dependencies (NumPy < 2.0, Flask)
├── scripts/
│   ├── build_jetson.sh       # Builds container image `particle-sim`
│   └── run_jetson.sh         # Runs container with NVIDIA runtime and USB camera
└── deepstream/
    ├── mediamtx.yml          # MediaMTX RTSP-to-WebRTC (WHEP) configuration
    ├── run_deepstream_pipeline.sh  # GStreamer hardware NVENC pipeline
    ├── setup_and_run.sh      # One-click launcher for DeepStream WebRTC
    └── web/
        └── index.html        # HTML5 WHEP WebRTC web player
```

---

## 3. Development Guidelines & Constraints

### Compatibility & Platform Rules
- **Jetson Nano (L4T / JetPack 4.6.x)**:
  - Python version: Python 3.6.
  - NumPy version: Must be `< 2.0` (e.g. `numpy>=1.19,<2.0`).
  - OpenCV: Use system OpenCV (`python3-opencv`) linked to Tegra acceleration. Never install conflicting pip `opencv-python` inside L4T containers.
  - CUDA: CUDA 10.2 / TensorRT 8.x.

### Backend Abstraction
- When adding or modifying tracking features, implement them against the normalized point format returned by `_extract_from_points()` in [`hand_tracker.py`](file:///home/ani/projects/particle_simulator/hand_tracker.py) so all backends (`mediapipe`, `jetson`, `mock`) remain consistent.

### Testing & Verification
- Always test changes with [`smoke_test.py`](file:///home/ani/projects/particle_simulator/smoke_test.py):
  ```bash
  python3 smoke_test.py --backend mock --frames 60
  ```
- Smoke test runs headlessly without camera hardware or display servers.

---

## 4. Operational Commands

### Running Locally (x86 / PC)
```bash
python3 main.py
# Open http://localhost:5000
```

### Running on Jetson Nano (Docker)
```bash
bash scripts/run_jetson.sh
# Open http://<jetson-ip>:5000
```

### Running DeepStream WebRTC Pipeline
```bash
cd deepstream
./setup_and_run.sh
# Open http://<jetson-ip>:8080
```
