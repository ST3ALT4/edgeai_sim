# ─────────────────────────────────────────
#  opencv_hands.py  —  MediaPipe hand models run by OpenCV's DNN module
#
#  Used on the laptop, because MediaPipe itself has no Python 3.6 build. The models
#  are the ONNX conversions published in OpenCV Zoo (Apache 2.0), and the
#  decoding follows the reference code there. The landmark model was
#  converted for OpenCV 4.6 by scripts/convert_hand_model.py.
#
#    frame -> palm detector -> rotated square crop per hand -> 21 landmarks
# ─────────────────────────────────────────

import cv2
import numpy as np

from hand_models import PALM_INPUT, HandFollower, LandmarkModel, decode_palms
from model_files import HAND_MODEL_CV46, PALM_MODEL, ensure

SEARCH_INTERVAL = 10   # frames between searches for a second hand


class OpenCVLandmarkModel(LandmarkModel):
    def __init__(self):
        self._net = cv2.dnn.readNet(HAND_MODEL_CV46)

    def forward(self, blob):
        landmarks, confidence, _, _ = _run(self._net, blob)
        return landmarks, float(confidence.ravel()[0])


def _run(net, blob):
    net.setInput(blob)
    return net.forward(net.getUnconnectedOutLayersNames())


class HandDetector:
    def __init__(self, max_hands=2):
        self.max_hands = max_hands
        self._palm_net = cv2.dnn.readNet(ensure(PALM_MODEL))
        self._follower = HandFollower(OpenCVLandmarkModel(), max_hands)
        self._frame_count = 0

    def detect(self, frame):
        """Return a (21, 2) array of pixel landmarks for each hand."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._frame_count += 1
        # Palm detection is slow on a CPU: search at once if there are no hands,
        # but only every few frames for a second one.
        known = self._follower.count
        search_due = self._frame_count % SEARCH_INTERVAL == 0
        search = known == 0 or (known < self.max_hands and search_due)
        return self._follower.update(rgb, self._palms(rgb) if search else [])

    def _palms(self, rgb):
        """Return the 7 palm keypoints, in pixels, of each detected palm."""
        h, w = rgb.shape[:2]
        side = max(h, w)
        # Pad equally on both sides to a square, as decode_palms() expects.
        left, top = (side - w) // 2, (side - h) // 2
        square = cv2.copyMakeBorder(rgb, top, side - h - top, left, side - w - left,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
        image = cv2.resize(square, (PALM_INPUT, PALM_INPUT)).astype(np.float32) / 255.0
        outputs = _run(self._palm_net, image[None])
        return decode_palms(outputs[0][0], outputs[1][0, :, 0], w, h, self.max_hands)
