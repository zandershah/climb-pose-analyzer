"""Reading a clip one frame at a time, scaled so the long side is a fixed size."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

LONG_SIDE = 1280


def frame_size(width: int, height: int, long_side: int = LONG_SIDE) -> tuple[int, int]:
    scale = long_side / max(width, height)
    return int(round(width * scale / 2) * 2), int(round(height * scale / 2) * 2)


def open_clip(path: Path) -> tuple[cv2.VideoCapture, float, tuple[int, int]]:
    """OpenCV applies the rotation stored in phone videos, so frames come out upright."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    ok, first = cap.read()
    if not ok:
        raise RuntimeError(f"video has no frames: {path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    h, w = first.shape[:2]
    return cap, fps, frame_size(w, h)


def frames(path: Path) -> Iterator[np.ndarray]:
    cap, _, size = open_clip(path)
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
