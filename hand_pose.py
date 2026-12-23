# ─────────────────────────────────────────
#  hand_pose.py  —  Decoding for NVIDIA's ResNet-18 hand pose model
#
#  Shared by both runtimes, so they read the model identically:
#    ds_main.py       GPU, DeepStream nvinfer (TensorRT)
#    opencv_hands.py  CPU, OpenCV DNN
#
#  The model (trt_pose_hand, "resnet18-hand" in jetson-inference) sees the whole
#  frame stretched to 224x224 and returns two 56x56 grids:
#    cmap  21 heatmaps, one per joint: how likely the joint is in each cell
#    paf   20 vector fields, one per bone, pointing along the bone
#  Peaks in cmap are joints. The vectors tell which joints belong to one hand.
# ─────────────────────────────────────────

import cv2
import numpy as np

INPUT_SIZE = 224
GRID = 56
JOINTS = 21

# Input normalisation: (RGB 0-255 - mean) * scale. nvinfer accepts only one
# scale, so both runtimes use the average of the three ImageNet deviations.
# deepstream/hand_pose.txt repeats these numbers.
INPUT_MEAN = (123.675, 116.28, 103.53)
INPUT_SCALE = 1.0 / (255 * 0.226)

PEAK_THRESHOLD = 0.15
LINK_THRESHOLD = 0.15
MIN_JOINTS = 13       # fewer than this is not a usable hand
MAX_PEAKS = 4         # per joint; bounds the matching cost
LINK_SAMPLES = 7      # points checked along each bone
WINDOW = 5            # cells used to place a peak more finely than the grid

# The model numbers each finger from tip (1) to base (4). The rest of the app
# uses the common order, base first, so joint i of ours is ORDER[i] of theirs.
ORDER = [0] + [base + 3 - i for base in (1, 5, 9, 13, 17) for i in range(4)]

# The model's bones as (vector field, inner joint, outer joint, sign), ordered from
# the palm outward. Within a finger its vectors point inward, hence the -1.
_BONES = [(finger, 0, 4 * finger + 4, 1) for finger in range(5)] + [
    (5 + 3 * finger + i, 4 * finger + 2 + i, 4 * finger + 1 + i, -1)
    for i in (2, 1, 0) for finger in range(5)]


def _find_peaks(cmap):
    """Up to MAX_PEAKS (n, 2) arrays of x, y grid positions for each joint."""
    maps = np.ascontiguousarray(cmap.transpose(1, 2, 0))
    is_peak = (maps >= cv2.dilate(maps, np.ones((WINDOW, WINDOW)))) & (maps > PEAK_THRESHOLD)
    half = WINDOW // 2
    peaks = [[] for _ in range(JOINTS)]
    rows, cols, joints = np.nonzero(is_peak)
    for i in np.argsort(-maps[rows, cols, joints]):
        y, x, joint = rows[i], cols[i], joints[i]
        if len(peaks[joint]) == MAX_PEAKS:
            continue
        # Weighted centre of the cells around the peak.
        top, left = max(y - half, 0), max(x - half, 0)
        cells = np.maximum(cmap[joint, top:y + half + 1, left:x + half + 1], 0)
        total = cells.sum()
        peaks[joint].append((
            left + cells.sum(axis=0).dot(np.arange(cells.shape[1])) / total,
            top + cells.sum(axis=1).dot(np.arange(cells.shape[0])) / total))
    return [np.array(p).reshape(-1, 2) for p in peaks]


def _link(field, starts, ends):
    """Match joints across one bone, best first. Returns {start: end} indices.

    field is (2, GRID, GRID): the y, then the x component of the bone's vectors.
    """
    if len(starts) == 0 or len(ends) == 0:
        return {}
    delta = ends[None] - starts[:, None]
    unit = delta / np.maximum(np.linalg.norm(delta, axis=2, keepdims=True), 1e-6)
    steps = ((np.arange(LINK_SAMPLES) + 0.5) / LINK_SAMPLES)[:, None, None, None]
    cells = np.rint(starts[None, :, None] + steps * delta[None]).astype(int)
    vectors = field[:, cells[..., 1], cells[..., 0]]
    # How well the field agrees with a straight bone between the two joints.
    scores = (vectors[1] * unit[..., 0] + vectors[0] * unit[..., 1]).mean(axis=0)
    links = {}
    for flat in np.argsort(-scores, axis=None):
        a, b = np.unravel_index(flat, scores.shape)
        if scores[a, b] < LINK_THRESHOLD:
            break
        if a not in links and b not in links.values():
            links[a] = b
    return links


def decode_hands(cmap, paf, width, height, max_hands=2):
    """Model outputs -> a list of (21, 2) pixel arrays, most complete first.

    Joints the model cannot see (often fingertips hidden in a fist) are NaN.
    """
    peaks = _find_peaks(cmap)
    hands = np.full((len(peaks[0]), JOINTS), -1)   # peak index of each joint
    hands[:, 0] = np.arange(len(peaks[0]))
    if len(hands) == 0:
        return []
    for k, start, end, sign in _BONES:
        links = _link(sign * paf[2 * k:2 * k + 2], peaks[start], peaks[end])
        for hand in hands:
            hand[end] = links.get(hand[start], -1)

    output = []
    for hand in sorted(hands, key=lambda hand: -(hand >= 0).sum())[:max_hands]:
        if (hand >= 0).sum() < MIN_JOINTS:
            continue
        points = np.full((JOINTS, 2), np.nan)
        for joint, i in enumerate(hand):
            if i >= 0:
                points[joint] = (peaks[joint][i] + 0.5) * (width / GRID, height / GRID)
        output.append(points[ORDER])
    return output
