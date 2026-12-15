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
    for _, t, f in frames_between(path):
        yield t, f


def frames_between(path: Path, start: float = 0.0, end: float | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    """(index in the clip, time in seconds, frame) for each frame from start to end seconds.

    Frames before start are skipped without converting them, which costs far less than
    analysing them.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    size = None
    try:
        index = -1
        while cap.grab():
            index += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t < start - 1e-6:
                continue
            if end is not None and t > end + 1e-6:
                return
            ok, f = cap.retrieve()
            if not ok:
                return
            if size is None:
                size = frame_size(f.shape[1], f.shape[0])
            yield index, t, cv2.resize(f, size, interpolation=cv2.INTER_AREA)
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
