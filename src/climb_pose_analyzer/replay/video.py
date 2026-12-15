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


def frames(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    """(time in seconds, frame) for each frame. OpenCV turns phone videos upright.

    Times come from the video's own clock: some phone clips report a frame rate their frames do
    not follow.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    size = None
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                return
            if size is None:
                size = frame_size(f.shape[1], f.shape[0])
            yield cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    finally:
        cap.release()


def frame_at(path: Path, index: int) -> np.ndarray:
    """One frame by its index, at the size frames() gives."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, f = cap.read()
        if not ok:
            raise ValueError(f"{path} has no frame {index}")
        return cv2.resize(f, frame_size(f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA)
    finally:
        cap.release()
