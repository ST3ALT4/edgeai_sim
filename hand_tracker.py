# ─────────────────────────────────────────
#  hand_tracker.py  —  Hand landmarks -> the features the gestures use
#
#  hands_from_landmarks() is shared by both runtimes. HandTracker is the
#  laptop's complete tracker; the Nano's lives in ds_main.py.
# ─────────────────────────────────────────

import os

import cv2
import numpy as np

from config import HAND_BACKEND, PINCH_THRESHOLD
from opencv_hands import HandDetector

# Indices into the 21 landmarks
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_BASE = 0, 4, 8, 9
PALM_POINTS = [0, 1, 5, 9, 13, 17]
FINGER_TIPS = [8, 12, 16, 20]     # without the thumb: its test is unreliable
FINGER_JOINTS = [6, 10, 14, 18]   # the middle (PIP) joint of the same fingers

BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _px(point):
    return int(point[0]), int(point[1])


def hand_features(points, width, height):
    """Describe one hand, given its (21, 2) landmarks in pixels.

    Nothing here depends on the hand's angle or distance from the camera.
    Landmarks may be NaN if hidden. The wrist never is.
    """
    palm = np.nanmean(points[PALM_POINTS], axis=0)
    # The tip of an extended finger is farther from the wrist than its joint.
    reach = np.linalg.norm(points - points[WRIST], axis=1)
    pinch_gap = np.linalg.norm(points[THUMB_TIP] - points[INDEX_TIP])
    pinch_dist = float(pinch_gap / max(reach[MIDDLE_BASE], 1e-6))   # in palm lengths
    if np.isnan(pinch_dist):
        pinch_dist = float("inf")   # not a pinch; NaN would never release a held body
    index_tip = points[INDEX_TIP]
    return {
        "palm_norm": (palm[0] / width, palm[1] / height),
        "palm_px": _px(palm),
        "index_tip_px": _px(palm if np.isnan(index_tip).any() else index_tip),
        # A hidden tip compares as False, which is right: it is usually folded.
        "fingers_up": (reach[FINGER_TIPS] > reach[FINGER_JOINTS]).tolist(),
        "pinch_dist": pinch_dist,
        "is_pinched": pinch_dist < PINCH_THRESHOLD,
    }


def _draw_landmarks(frame, points):
    pixels = {i: _px(point) for i, point in enumerate(points) if not np.isnan(point).any()}
    for pixel in pixels.values():
        cv2.circle(frame, pixel, 4, (0, 255, 0), -1)
    for a, b in BONES:
        if a in pixels and b in pixels:
            cv2.line(frame, pixels[a], pixels[b], (0, 200, 100), 1)


class HandNamer:
    """Name hands "left"/"right" by screen side, stable while they move.

    Two hands: the one further left is "left". One hand: it keeps the name of
    the nearest hand from the last frame, so a held body is not dropped when
    the hand crosses the middle of the screen.
    """
    def __init__(self):
        self._last_x = {}   # name -> last palm x (0-1), while visible

    def name(self, hands):
        """A list of hand_features() dicts -> {"left": .., "right": ..}"""
        output = {"left": None, "right": None}
        if len(hands) >= 2:
            hands = sorted(hands[:2], key=lambda data: data["palm_norm"][0])
            output.update(left=hands[0], right=hands[1])
        elif len(hands) == 1:
            x = hands[0]["palm_norm"][0]
            last = self._last_x or {"left": 0.25, "right": 0.75}
            output[min(last, key=lambda name: abs(last[name] - x))] = hands[0]
        self._last_x = {name: data["palm_norm"][0]
                        for name, data in output.items() if data is not None}
        return output


def hands_from_landmarks(landmark_arrays, namer, frame):
    """(21, 2) pixel landmark arrays -> named hand dicts, drawn onto frame."""
    height, width = frame.shape[:2]
    for points in landmark_arrays:
        _draw_landmarks(frame, points)
    return namer.name([hand_features(points, width, height) for points in landmark_arrays])


class HandTracker:
    """CPU hand tracking. Backends: "opencv", or "mock" (no hands, for tests)."""

    def __init__(self, backend=None):
        self.backend_name = backend or os.environ.get("HAND_BACKEND", HAND_BACKEND)
        if self.backend_name not in ("opencv", "mock"):
            raise ValueError("Unknown hand backend '{}'. Use opencv or mock."
                             .format(self.backend_name))
        self._detector = HandDetector() if self.backend_name == "opencv" else None
        self._namer = HandNamer()

    def process(self, frame):
        """Find the hands in a BGR frame, and draw them onto it."""
        landmarks = self._detector.detect(frame) if self._detector else []
        return hands_from_landmarks(landmarks, self._namer, frame)
