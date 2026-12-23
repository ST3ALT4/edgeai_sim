# ─────────────────────────────────────────
#  model_files.py  —  Locations and first-run download of the hand models
# ─────────────────────────────────────────

import hashlib
import os
import urllib.request

NETWORKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "networks")

PALM_MODEL = os.path.join(NETWORKS, "palm_detection_mediapipe_2023feb.onnx")
HAND_MODEL = os.path.join(NETWORKS, "handpose_estimation_mediapipe_2023feb.onnx")
# The same landmark network, rewritten so OpenCV 4.6 can load it. Committed to
# the repository; made by scripts/convert_hand_model.py. TensorRT needs the
# original: it ignores the rewritten attributes.
HAND_MODEL_CV46 = os.path.join(NETWORKS, "handpose_mediapipe_2023feb_cv46.onnx")

# Pinned to a commit, so the files cannot change or disappear.
_ZOO = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/")
_DOWNLOADS = {
    PALM_MODEL: ("palm_detection_mediapipe",
                 "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"),
    HAND_MODEL: ("handpose_estimation_mediapipe",
                 "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"),
}


def ensure(path):
    """Download the model at path if it is missing, verify it, return path."""
    if not os.path.exists(path):
        folder, sha256 = _DOWNLOADS[path]
        name = os.path.basename(path)
        print("[INFO] Downloading {} (~4 MB) ...".format(name))
        with urllib.request.urlopen(_ZOO + folder + "/" + name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError("Checksum mismatch for " + name)
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
    return path
