# Gravity Lab

A hand-controlled gravity simulator. Pinch to create planets, throw them into
orbit, and make a fist to bend space around your hand.

## Controls

| Gesture | Effect |
|---------|--------|
| Pinch empty space | Create a body; it gains mass while you hold it |
| Flick and release | Launch it |
| Pinch a body | Grab it, then move or throw it |
| Fist | Gravity well at your palm |
| Two open palms | Hold, then apart = faster time, together = slower |

Everything except the time gesture works with one hand.
Buttons on the web page load presets (solar system, binary star, figure-8,
galaxy flyby, empty space), pause, change speed and clear trails.

## Physics

- Newtonian N-body gravity, softened at very short range so forces stay finite.
- Velocity Verlet integration with a fixed 1/240 s step. There is no damping,
  speed limit or edge wrapping, so energy and momentum are conserved.
- Bodies that touch merge into one. Mass and momentum are conserved, but some
  kinetic energy is lost, so total energy drops at each merge.
- The display shows kinetic, potential and total energy. "Drift" is the
  numerical error since you last touched the system or two bodies merged.
- The galaxy's 400 stars are massless tracers: they feel gravity but exert none.

Units are pixels, simulated seconds and an arbitrary mass unit; see `config.py`.

## Two ways to run it

| | Laptop | Jetson Nano |
|---|---|---|
| Program | `main.py` | `ds_main.py` (DeepStream 6.0.1, in Docker) |
| Hand tracking | ResNet-18 hand, OpenCV on the CPU | ResNet-18 hand, TensorRT on the GPU |
| Video to browser | MJPEG | Hardware H.264 over WebRTC |

Physics, gestures, drawing, hand model and web page are the same code. Both use
Python 3.6, matching L4T R32.7.x (JetPack 4.6.x), the last release for the Nano.

## Hand tracking

Hands are found by NVIDIA's `resnet18-hand` pose model, from
[trt_pose_hand](https://github.com/NVIDIA-AI-IOT/trt_pose_hand) and
[jetson-inference](https://github.com/dusty-nv/jetson-inference). It returns 21
joint heatmaps and 20 part affinity fields; `hand_pose.py` turns them into hands.

It sees the whole frame at 224x224, so stay fairly close to the camera and keep
your hands upright: upside-down hands are often missed.

## Laptop

```bash
scripts/setup_laptop.sh          # once: creates ./venv with Python 3.6.9
venv/bin/python main.py          # then open http://localhost:5000
venv/bin/python smoke_test.py    # checks without a camera
```

`uv` has no Python 3.6 builds, so the script takes Python from conda-forge.
The first run downloads the hand model (77 MB). The model takes about 60 ms per
frame on a laptop CPU, so expect around 15 FPS.

## Jetson Nano

Needs JetPack 4.6.x with its NVIDIA container runtime, and a USB webcam that
supports MJPEG at 640x360.

```bash
scripts/build.sh     # once: builds the image `gravity-lab` (0.4 GB base download)
scripts/run.sh       # then open http://<nano-ip>:5000
```

The image contains no CUDA: the Nano shares its own CUDA and TensorRT libraries
with the container. The first run downloads the hand model (77 MB) and builds its
TensorRT engine, which takes several minutes; both are then cached in `networks/`.

At start-up, look for `[INFO] H.264 encoder: hardware`. If it reports software
instead, it still works, but slowly. A `[PERF]` line then shows the frame rate
every 5 seconds.

Options:

```bash
CAMERA_DEVICE=/dev/video1 scripts/run.sh
CAMERA_DEVICE=/path/video.avi scripts/run.sh   # a file instead of a camera
MODE=cpu scripts/run.sh                        # main.py in the same container
```

Ports: 5000 (page), 8889 (WebRTC signalling), 8189/UDP (WebRTC video).

## Troubleshooting

- **Camera not found**: check `ls /dev/video*`, or set `CAMERA_DEVICE`.
- **Page loads but no video on the Nano**: check that ports 8889 and 8189/UDP are reachable.
- **`Illegal instruction` on the Nano outside Docker**: `export OPENBLAS_CORETYPE=ARMV8`.
- **Slow on the Nano**: `sudo nvpmodel -m 0 && sudo jetson_clocks`, then lower `TRACER_COUNT` in `config.py`.
- **Engine errors after copying the project between machines**: delete `networks/*.engine`; they only fit the GPU that built them.
- **Pinch hard to trigger or release**: adjust `PINCH_THRESHOLD` and `PINCH_RELEASE` in `config.py`.
