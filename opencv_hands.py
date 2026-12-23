# ─────────────────────────────────────────
#  opencv_hands.py  —  The hand pose model on the CPU (OpenCV DNN)
#
#  For the laptop. The Nano runs the same model on its GPU: see ds_main.py.
# ─────────────────────────────────────────

import cv2

from hand_pose import INPUT_MEAN, INPUT_SCALE, INPUT_SIZE, decode_hands
from model_files import HAND_MODEL, ensure_hand_model


class HandDetector:
    def __init__(self, max_hands=2):
        self.max_hands = max_hands
        ensure_hand_model()
        self._net = cv2.dnn.readNet(HAND_MODEL)

    def detect(self, frame):
        """Return a (21, 2) array of pixel landmarks for each hand (BGR frame)."""
        height, width = frame.shape[:2]
        self._net.setInput(cv2.dnn.blobFromImage(
            frame, INPUT_SCALE, (INPUT_SIZE, INPUT_SIZE), INPUT_MEAN, swapRB=True))
        cmap, paf = self._net.forward(("cmap", "paf"))
        return decode_hands(cmap[0], paf[0], width, height, self.max_hands)
