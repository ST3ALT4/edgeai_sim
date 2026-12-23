# ─────────────────────────────────────────
#  model_files.py  —  Location and first-run download of the hand model
# ─────────────────────────────────────────

import hashlib
import os
import shutil
import tarfile
import urllib.request

NETWORKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "networks")
HAND_MODEL = os.path.join(NETWORKS, "pose_resnet18_hand.onnx")

# NVIDIA's resnet18-hand, from the jetson-inference model list.
_URL = "https://nvidia.box.com/shared/static/srfcadyqv4eaeq6lvu5qpsm6l5oatcnq.gz"
_SHA256 = "a53fdd3b78df1d90f5fc81e10c48d7175bf50242e5e8d276f00d7c1d4ffef0f8"
_MEMBER = "Pose-ResNet18-Hand/pose_resnet18_hand.onnx"


def ensure_hand_model():
    """Download, verify and unpack the hand model if it is missing."""
    if os.path.exists(HAND_MODEL):
        return
    print("[INFO] Downloading the ResNet-18 hand model (77 MB) ...")
    os.makedirs(NETWORKS, exist_ok=True)
    archive, partial = HAND_MODEL + ".tar.gz.part", HAND_MODEL + ".part"
    try:
        digest = hashlib.sha256()
        with urllib.request.urlopen(_URL, timeout=60) as response, open(archive, "wb") as f:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != _SHA256:
            raise RuntimeError("Checksum mismatch for the hand model")
        with tarfile.open(archive) as tar, open(partial, "wb") as f:
            shutil.copyfileobj(tar.extractfile(_MEMBER), f)
        os.replace(partial, HAND_MODEL)
    finally:
        for path in (archive, partial):
            if os.path.exists(path):
                os.remove(path)
