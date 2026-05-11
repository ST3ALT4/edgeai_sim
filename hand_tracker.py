import math
import os
import platform
import sys
import urllib.request

from config import (
    HAND_BACKEND,
    JETSON_POSE_MODEL,
    JETSON_POSE_THRESHOLD,
    PINCH_THRESHOLD,
)

try:
    import cv2
    _CV2_IMPORT_ERROR = None
except Exception as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

def _ensure_mediapipe_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Downloading hand_landmarker.task (~6 MB) ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Download complete.")

def _require_cv2():
    if cv2 is None:
        raise RuntimeError(
            "OpenCV import failed. Ensure cv2 is installed."
        ) from _CV2_IMPORT_ERROR

def _draw_landmarks(frame, landmarks_px):
    if cv2 is None:
        return
    for x, y in landmarks_px:
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
    for a, b in CONNECTIONS:
        if a < len(landmarks_px) and b < len(landmarks_px):
            cv2.line(frame, landmarks_px[a], landmarks_px[b], (0, 200, 100), 1)

def _count_fingers(pts):
    fingers = []
    # Thumb: based on horizontal position relative to IP joint
    fingers.append(pts[4][0] < pts[3][0])
    # Other 4 fingers: based on vertical tip position relative to PIP joint
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        fingers.append(pts[tip][1] < pts[pip][1])
    return fingers

def _extract_from_points(pts, w, h):
    if len(pts) < 21:
        return None

    palm_x = sum(pts[i][0] for i in [0, 1, 5, 9, 13, 17]) / 6
    palm_y = sum(pts[i][1] for i in [0, 1, 5, 9, 13, 17]) / 6

    fingers_up = _count_fingers(pts)
    finger_count = sum(fingers_up)

    pinch_dist = math.hypot(pts[4][0] - pts[8][0], pts[4][1] - pts[8][1])
    is_pinched = pinch_dist < PINCH_THRESHOLD

    wrist = pts[0]
    mid_mcp = pts[9]
    angle_rad = math.atan2(mid_mcp[1] - wrist[1], mid_mcp[0] - wrist[0])
    tilt_deg = math.degrees(angle_rad)

    fingertips_norm = [pts[i] for i in [4, 8, 12, 16, 20]]
    fingertips_px = [(int(x * w), int(y * h)) for x, y in fingertips_norm]

    return {
        "palm_norm": (palm_x, palm_y),
        "palm_px": (int(palm_x * w), int(palm_y * h)),
        "finger_count": int(finger_count),
        "fingers_up": fingers_up,
        "is_pinched": bool(is_pinched),
        "pinch_dist": float(pinch_dist),
        "tilt_deg": float(tilt_deg),
        "fingertips_px": fingertips_px,
        "index_tip_px": fingertips_px[1],
        "landmarks_px": [(int(x * w), int(y * h)) for x, y in pts]
    }

def _try_import_jetson():
    extra_paths = ["/jetson-inference/build/aarch64/lib/python", "/usr/lib/python3/dist-packages"]
    for p in extra_paths:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    try:
        import jetson_utils as _ju
        import jetson_inference as _ji
        return _ju, _ji
    except ImportError:
        try:
            import jetson.utils as _ju
            import jetson.inference as _ji
            return _ju, _ji
        except ImportError as e:
            raise ImportError("Could not import jetson bindings.") from e

class _MediaPipeBackend:
    def __init__(self):
        _require_cv2()
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        _ensure_mediapipe_model()
        self.mp = mp
        self.landmarker = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2
            )
        )
        self._ts_ms = 0
        self.name = "mediapipe"

    def process(self, frame):
        self._ts_ms += 33
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.landmarker.detect_for_video(mp_image, self._ts_ms)
        
        output = {"left": None, "right": None}
        for lm_list, handedness in zip(result.hand_landmarks, result.handedness):
            label = "Right" if handedness[0].category_name == "Left" else "Left"
            pts = [(lm.x, lm.y) for lm in lm_list]
            data = _extract_from_points(pts, w, h)
            if data:
                _draw_landmarks(frame, data["landmarks_px"])
                output[label.lower()] = data
        return output

    def release(self):
        self.landmarker.close()

class _JetsonBackend:
    def __init__(self):
        _require_cv2()
        ju, ji = _try_import_jetson()
        self._cudaFromNumpy = ju.cudaFromNumpy
        self._cudaDeviceSynchronize = ju.cudaDeviceSynchronize
        
        # Explicitly using resnet18-hand
        model_name = "resnet18-hand"
        threshold = float(os.environ.get("JETSON_POSE_THRESHOLD", JETSON_POSE_THRESHOLD))
        self.net = ji.poseNet(model_name, threshold=threshold)
        self.name = f"jetson:{model_name}"

    def process(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cuda_img = self._cudaFromNumpy(rgb)
        poses = self.net.Process(cuda_img)
        self._cudaDeviceSynchronize()

        hand_data = None
        if len(poses) > 0:
            pose = poses[0]
            pts = []
            for i in range(21):
                idx = pose.FindKeypoint(i)
                if idx >= 0:
                    kp = pose.Keypoints[idx]
                    pts.append((kp.x / w, kp.y / h))
                else:
                    pts.append((0.0, 0.0))
            
            hand_data = _extract_from_points(pts, w, h)
            if hand_data:
                _draw_landmarks(frame, hand_data["landmarks_px"])

        # Note: resnet18-hand is usually optimized for single-hand detection
        return {"left": hand_data, "right": None}

    def release(self):
        pass

class _MockBackend:
    def __init__(self):
        self.name = "mock"
        self._tick = 0
    def process(self, frame):
        self._tick += 1
        return {"left": None, "right": None}
    def release(self):
        pass

def _resolve_backend_name(backend_name):
    if backend_name is None:
        backend_name = os.environ.get("HAND_BACKEND", HAND_BACKEND)
    backend_name = backend_name.lower().strip()
    if backend_name == "auto":
        return "jetson" if platform.machine().lower() in ("aarch64", "arm64") else "mediapipe"
    return backend_name

class HandTracker:
    def __init__(self, backend=None):
        resolved = _resolve_backend_name(backend)
        if resolved == "mediapipe":
            self._impl = _MediaPipeBackend()
        elif resolved == "jetson":
            try:
                self._impl = _JetsonBackend()
            except Exception as e:
                print(f"[WARN] Jetson failed: {e}. Falling back to Mock.")
                self._impl = _MockBackend()
        else:
            self._impl = _MockBackend()
        self.backend_name = self._impl.name

    def process(self, frame):
        return self._impl.process(frame)

    def release(self):
        self._impl.release()
