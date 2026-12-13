"""Placing every frame on one picture of the wall by matching background features."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FEATURE_SCALE = 0.75
MAX_FEATURES = 2500
MIN_DIRECT_INLIERS = 60
MIN_WEAK_INLIERS = 25
AGREE_FRACTION = 0.03  # of the frame diagonal
MIN_NEIGHBOR_INLIERS = 20
PERSON_MARGIN = 40
# Four points spread over the frame; their positions are interpolated between sampled frames.
_ANCHORS = np.float32([[0.14, 0.16], [0.86, 0.16], [0.86, 0.86], [0.14, 0.86]])


@dataclass
class Features:
    points: np.ndarray  # (n, 2) in full-frame pixels
    descriptors: np.ndarray | None


_sift = cv2.SIFT_create(MAX_FEATURES, contrastThreshold=0.02)
_matcher = cv2.BFMatcher()


def person_mask(shape: tuple[int, int], people: list[np.ndarray], scale: float = 1.0) -> np.ndarray:
    """255 where the wall can be used, 0 inside each person's box."""
    mask = np.full(shape, 255, np.uint8)
    for k in people:
        xy = k[:, :2][np.isfinite(k[:, 0])]
        if len(xy) == 0:
            continue
        x0, y0 = (xy.min(0) - PERSON_MARGIN) * scale
        x1, y1 = (xy.max(0) + PERSON_MARGIN) * scale
        mask[max(0, int(y0)) : max(0, int(y1)), max(0, int(x0)) : max(0, int(x1))] = 0
    return mask


def features(frame: np.ndarray, people: list[np.ndarray]) -> Features:
    small = cv2.resize(frame, None, fx=FEATURE_SCALE, fy=FEATURE_SCALE, interpolation=cv2.INTER_AREA)
    kp, desc = _sift.detectAndCompute(small, person_mask(small.shape[:2], people, FEATURE_SCALE))
    return Features(np.float32([p.pt for p in kp]).reshape(-1, 2) / FEATURE_SCALE, desc)


def homography(a: Features, b: Features) -> tuple[np.ndarray | None, int]:
    """Maps points of a onto b, with the number of matches that agree."""
    if a.descriptors is None or b.descriptors is None or len(a.descriptors) < 8 or len(b.descriptors) < 8:
        return None, 0
    good = [m for m in _matcher.knnMatch(a.descriptors, b.descriptors, k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 12:
        return None, 0
    src = a.points[[m[0].queryIdx for m in good]]
    dst = b.points[[m[0].trainIdx for m in good]]
    h, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0)
    if h is None:
        return None, 0
    return h, int(inliers.sum())


def _agree(h1: np.ndarray, h2: np.ndarray, size: tuple[int, int]) -> bool:
    anchors = (_ANCHORS * np.float32(size))[None]
    d = np.linalg.norm(cv2.perspectiveTransform(anchors, h1) - cv2.perspectiveTransform(anchors, h2), axis=2).max()
    return d < AGREE_FRACTION * float(np.hypot(*size))


def chain(
    direct: list[np.ndarray | None], inliers: list[int], to_previous: list[np.ndarray | None], size: tuple[int, int]
) -> list[np.ndarray | None]:
    """Places every sample on the wall from its direct match or through its neighbors.

    direct[j] maps sample j onto the wall, to_previous[j] maps sample j onto sample j-1. Strong
    direct matches are kept. A gap is filled from whichever side has the nearer strong match, and a
    weak direct match replaces the carried-over estimate only where the two agree: from an unusual
    viewpoint every match can be weak, and the wall's regular bolt holes can give a wrong one. If no
    sample matches strongly, the best weak one starts the chain.
    """
    n = len(direct)
    usable = [direct[j] is not None and inliers[j] >= MIN_WEAK_INLIERS for j in range(n)]
    strong = [j for j in range(n) if usable[j] and inliers[j] >= MIN_DIRECT_INLIERS]
    if not strong and any(usable):
        strong = [int(np.argmax([inliers[j] if usable[j] else -1 for j in range(n)]))]
    out: list[np.ndarray | None] = [None] * n
    for j in strong:
        out[j] = direct[j]

    def settle(j: int, estimate: np.ndarray) -> None:
        out[j] = direct[j] if usable[j] and _agree(direct[j], estimate, size) else estimate

    for j in range(1, n):
        if out[j] is None and out[j - 1] is not None and to_previous[j] is not None:
            earlier = [g for g in strong if g < j]
            later = [g for g in strong if g > j]
            if not later or (earlier and j - earlier[-1] <= later[0] - j):
                settle(j, out[j - 1] @ to_previous[j])
    for j in range(n - 2, -1, -1):
        if out[j] is None and out[j + 1] is not None and to_previous[j + 1] is not None:
            settle(j, out[j + 1] @ np.linalg.inv(to_previous[j + 1]))
    return out


def per_frame(samples: list[np.ndarray | None], step: int, n_frames: int, size: tuple[int, int]) -> np.ndarray:
    """(n_frames, 3, 3) homographies, NaN where a frame could not be placed."""
    anchors = _ANCHORS * np.float32(size)
    corners = np.array([cv2.perspectiveTransform(anchors[None], h)[0] if h is not None else np.full((4, 2), np.nan) for h in samples])
    out = np.full((n_frames, 3, 3), np.nan)
    last = len(samples) - 1
    for i in range(n_frames):
        j = min(i // step, last)
        k = min(j + 1, last)
        t = (i - step * j) / step
        if not np.isfinite(corners[k]).all():
            p = corners[j]
        elif not np.isfinite(corners[j]).all():
            p = corners[k]
        else:
            p = corners[j] * (1 - t) + corners[k] * t
        if np.isfinite(p).all():
            out[i] = cv2.getPerspectiveTransform(anchors, np.float32(p))
    return out
