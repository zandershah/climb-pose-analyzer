"""Remove detections where the pose model locked onto something other than the climber."""

from __future__ import annotations

import dataclasses

import numpy as np

from .extract import ExtractionResult
from .landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from .util import scan_true_runs


def reject_false_detections(
    extraction: ExtractionResult,
    min_run_seconds: float = 0.5,
    max_drop_speed: float = 20.0,
    max_climb_speed: float = 0.5,
    max_flicker_frames: int = 10,
) -> ExtractionResult:
    """Blank short detection runs that the climber could not have moved to.

    The model briefly places skeletons on holds when it loses the climber. Its
    visibility score stays near 1.0 for these, so it cannot be used to filter them.
    A run with under min_run_seconds of detected frames is kept only if it is near the
    last accepted position, allowing for max_climb_speed, or below it and reachable at
    max_drop_speed (both in torso lengths per second). This also accepts a short false
    detection below the climber.
    """
    if not extraction.detected.any():
        return extraction

    kp = extraction.keypoints
    to_height_units = np.array([extraction.width / extraction.height, 1.0])
    hips = kp[:, [LEFT_HIP, RIGHT_HIP], :2].mean(axis=1) * to_height_units
    shoulders = kp[:, [LEFT_SHOULDER, RIGHT_SHOULDER], :2].mean(axis=1) * to_height_units
    torso = float(np.nanmedian(np.linalg.norm(shoulders - hips, axis=1)))

    min_run = max(1, int(round(min_run_seconds * extraction.fps)))
    detected = extraction.detected.copy()
    last: int | None = None
    runs: list[tuple[int, int]] = []
    for start, end in scan_true_runs(extraction.detected):
        if runs:
            prev_start, prev_end = runs[-1]
            moved = np.linalg.norm(hips[start] - hips[prev_end - 1])
            if start - prev_end <= max_flicker_frames and moved <= 0.5 * torso:
                runs[-1] = (prev_start, end)
                continue
        runs.append((start, end))

    for start, end in runs:
        if extraction.detected[start:end].sum() < min_run:
            plausible = False
            if last is not None:
                move = hips[start] - hips[last]
                distance = np.linalg.norm(move) / torso
                elapsed = (start - last) / extraction.fps
                same_place = distance <= 0.5 + max_climb_speed * elapsed
                continues_drop = move[1] >= 0 and distance <= max_drop_speed * elapsed
                plausible = same_place or continues_drop
            if not plausible:
                detected[start:end] = False
                continue
        last = end - 1

    keypoints = kp.copy()
    keypoints[~detected] = np.nan
    return dataclasses.replace(extraction, keypoints=keypoints, detected=detected)
