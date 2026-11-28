"""COCO-17 keypoint definitions."""

import numpy as np

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
NUM_KEYPOINTS = len(KEYPOINT_NAMES)
NAME_TO_IDX = {n: i for i, n in enumerate(KEYPOINT_NAMES)}

# Per-keypoint OKS sigmas from the official COCO evaluation (pycocotools).
SIGMAS = np.array(
    [0.26, 0.25, 0.25, 0.35, 0.35, 0.79, 0.79, 0.72, 0.72, 0.62, 0.62, 1.07, 1.07, 0.87, 0.87, 0.89, 0.89]
) / 10.0

# (left, right) index pairs
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]

SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7),
    (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]


def flip_indices() -> np.ndarray:
    """Permutation that swaps every left/right pair."""
    perm = np.arange(NUM_KEYPOINTS)
    for l, r in FLIP_PAIRS:
        perm[l], perm[r] = r, l
    return perm
