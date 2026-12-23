# ─────────────────────────────────────────
#  hand_models.py  —  Pre- and post-processing for the MediaPipe hand models
#
#  Shared by both runtimes, so they decode the models identically:
#    opencv_hands.py               CPU, OpenCV DNN (no-GPU fallback)
#    ds_main.py, trt_landmarks.py  GPU, DeepStream nvinfer / TensorRT
#
#  Two models: a palm detector (192x192) finds palms and 7 palm keypoints;
#  a landmark model (224x224) turns a crop around each palm into 21 points.
# ─────────────────────────────────────────

import cv2
import numpy as np

PALM_INPUT = 192
HAND_INPUT = 224
PALM_THRESHOLD = 0.5
HAND_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3

# The palm detector's 7 keypoints, as indices into the 21 hand landmarks.
PALM_LANDMARKS = [0, 5, 9, 13, 17, 1, 2]

# Crop around the palm keypoints, wide enough to include the fingers.
CROP_SCALE = 3.0
CROP_SHIFT = -0.4   # toward the fingertips, in palm sizes


def make_anchors():
    """Anchor centres: 2 per cell on a 24x24 grid, then 6 per cell on 12x12."""
    layers = []
    for cells, per_cell in ((24, 2), (12, 6)):
        centers = (np.arange(cells) + 0.5) / cells
        x, y = np.meshgrid(centers, centers)
        layers.append(np.repeat(np.column_stack([x.ravel(), y.ravel()]), per_cell, axis=0))
    return np.vstack(layers)


ANCHORS = make_anchors()


def decode_palms(raw, logits, width, height, max_hands):
    """Turn palm detector outputs into a list of (7, 2) pixel keypoint arrays.

    raw is (2016, 18) and logits is (2016,). The detector input must be the
    frame scaled to fit 192x192 and padded equally on both sides.
    """
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    candidates = np.where(scores > PALM_THRESHOLD)[0]
    if len(candidates) == 0:
        return []
    raw, scores = raw[candidates], scores[candidates]
    side = max(width, height)
    left, top = (side - width) / 2.0, (side - height) / 2.0
    # Column pairs: box centre offset, box size, then 7 keypoint offsets.
    points = raw.reshape(-1, 9, 2) / PALM_INPUT
    size = points[:, 1] * side
    points = (points + ANCHORS[candidates][:, None, :]) * side - (left, top)
    boxes = np.hstack([points[:, 0] - size / 2, size])
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), PALM_THRESHOLD, NMS_THRESHOLD)
    return [points[i, 2:] for i in np.array(keep).ravel()[:max_hands]]


def crop_affine(palm):
    """Affine map from frame pixels to the landmark model's upright 224x224 crop.

    The model was trained on upright hands and loses sideways ones without
    the rotation.
    """
    # Rotate so that wrist (0) -> middle finger base (2) points straight up.
    dx, dy = palm[2] - palm[0]
    angle = np.degrees(np.arctan2(dy, dx)) + 90.0
    rotation = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0)[:, :2]
    upright = palm.dot(rotation.T)
    low, high = upright.min(axis=0), upright.max(axis=0)
    center = (low + high) / 2 + (0.0, CROP_SHIFT * (high - low)[1])
    scale = HAND_INPUT / max((high - low).max() * CROP_SCALE, 1.0)
    return np.hstack([rotation * scale, (HAND_INPUT / 2 - center * scale).reshape(2, 1)])


def landmarks_to_frame(landmarks, affine):
    """Map the model's (21, 2) crop-space landmarks back to frame pixels."""
    inverse = cv2.invertAffineTransform(affine)
    return landmarks.dot(inverse[:, :2].T) + inverse[:, 2]


def is_same_hand(palm_a, palm_b):
    """True if two sets of palm keypoints overlap enough to be one hand."""
    size = np.ptp(palm_a, axis=0).max()
    return np.linalg.norm(palm_a.mean(axis=0) - palm_b.mean(axis=0)) < size / 2


class LandmarkModel:
    """Finds 21 landmarks around a palm. Subclasses only run the network."""

    def forward(self, blob):
        """(1, 224, 224, 3) RGB in 0-1 -> (63 landmark values, confidence)."""
        raise NotImplementedError

    def infer(self, rgb, palm):
        """(21, 2) pixel landmarks for the hand around palm, or None."""
        affine = crop_affine(palm)
        crop = cv2.warpAffine(rgb, affine, (HAND_INPUT, HAND_INPUT))
        landmarks, confidence = self.forward(crop[None].astype(np.float32) / 255.0)
        if confidence < HAND_THRESHOLD:
            return None
        return landmarks_to_frame(landmarks.reshape(21, 3)[:, :2], affine)


class HandFollower:
    """Follows hands from frame to frame, for either runtime.

    The palm detector often misses fists and pinches. The landmark model does
    not, so a hand is followed from its previous landmarks for as long as that
    model still recognises it, and the detector is only needed to find new hands.
    """

    def __init__(self, landmark_model, max_hands=2):
        self.max_hands = max_hands
        self._model = landmark_model
        self._hands = []

    @property
    def count(self):
        return len(self._hands)

    def update(self, rgb, new_palms):
        """Return (21, 2) pixel landmarks per hand, trying known hands first."""
        palms = [hand[PALM_LANDMARKS] for hand in self._hands] + list(new_palms)
        self._hands = []
        for palm in palms:
            if len(self._hands) == self.max_hands:
                break
            if self._is_known(palm):
                continue
            hand = self._model.infer(rgb, palm)
            if hand is not None and not self._is_known(hand[PALM_LANDMARKS]):
                self._hands.append(hand)
        return list(self._hands)

    def _is_known(self, palm):
        """True if palm overlaps a hand already found in this frame."""
        return any(is_same_hand(palm, hand[PALM_LANDMARKS]) for hand in self._hands)
