"""Small signal-processing helpers shared across the detection-signal modules."""

from __future__ import annotations

import numpy as np


def fill_short_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate NaN runs of length <= max_gap; leave longer runs as NaN."""
    out = values.copy()
    n = len(out)
    is_nan = np.isnan(out)
    i = 0
    while i < n:
        if not is_nan[i]:
            i += 1
            continue
        j = i
        while j < n and is_nan[j]:
            j += 1
        gap_len = j - i
        if gap_len <= max_gap and i > 0 and j < n:
            out[i:j] = np.linspace(out[i - 1], out[j], gap_len + 2)[1:-1]
        i = j
    return out


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def scan_true_runs(mask: np.ndarray, offset: int = 0) -> list[tuple[int, int]]:
    """Contiguous [start, end) index ranges where mask is True, shifted by offset."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        runs.append((i + offset, j + offset))
        i = j
    return runs


def clean_runs(mask: np.ndarray, min_true_run: int, bridge_false_run: int) -> np.ndarray:
    """Bridge short False gaps inside True runs, then drop True runs that are still short."""
    out = mask.copy()
    n = len(out)

    for i, j in scan_true_runs(~out):
        if i > 0 and j < n and (j - i) <= bridge_false_run:
            out[i:j] = True

    for i, j in scan_true_runs(out):
        if (j - i) < min_true_run:
            out[i:j] = False

    return out
