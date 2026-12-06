"""Easy-tier detection signals, computed from hip-center motion only.

No hold/route detection (out of scope for v0, see the project doc). Everything
here reads off the pose keypoints alone:

- attempt segmentation: contiguous periods where the hips sit well above the
  climber's resting/standing height ("on wall") vs not ("off wall").
- stall detection: within an attempt, sustained periods of near-zero hip
  speed (reading the route / stuck at a crux).
- movement efficiency: per attempt, net vertical gain over total hip-path
  length traveled -- how much of the climber's motion was wasted sideways
  wobble vs net upward progress.
- limb usage asymmetry (see limb_usage.py): per attempt, which hand/foot
  moved more and how long each dwelled per placement.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .extract import ExtractionResult
from .landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from .limb_usage import LimbUsage, compute_limb_usage
from .util import clean_runs, fill_short_gaps, scan_true_runs, smooth


@dataclass
class StallEvent:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class Attempt:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    peak_frame: int  # frame of highest point reached (min hip_y) within the attempt
    peak_time: float
    # Efficiency is measured over the ascent only (start -> peak), not the
    # full attempt: most attempts end with the climber back near the ground
    # (topped out and down-climbed, fell, got lowered), so start-to-end
    # displacement would wash out to ~0 for nearly every attempt regardless
    # of how clean the climbing itself was.
    movement_efficiency: float
    net_vertical_gain: float
    ascent_path_length: float
    limb_usage: LimbUsage
    stalls: list[StallEvent] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class SignalsResult:
    hip_center: np.ndarray  # (n, 2) normalized x,y, NaN-filled gaps interpolated
    on_wall: np.ndarray  # (n,) bool, after cleanup
    speed: np.ndarray  # (n,) fraction-of-frame-height / sec (aspect-corrected)
    torso_scale: float
    attempts: list[Attempt]


def compute_signals(
    extraction: ExtractionResult,
    floor_percentile: float = 90.0,
    on_wall_margin: float = 0.08,
    min_attempt_seconds: float = 1.0,
    bridge_gap_seconds: float = 0.5,
    stall_speed_fraction: float = 0.12,
    min_stall_seconds: float = 1.0,
    smooth_seconds: float = 0.15,
    max_interp_gap_frames: int = 10,
) -> SignalsResult:
    fps = extraction.fps
    kp = extraction.keypoints
    # x is normalized by width, y by height; for a non-square frame (this is
    # portrait video) a unit of normalized x and a unit of normalized y are
    # different physical distances. Scaling dx by this factor before combining
    # with dy via hypot puts both in "fraction of frame height" units, so
    # distance/speed/torso_scale reflect true (aspect-corrected) motion rather
    # than overweighting whichever axis the frame is narrower on.
    aspect = extraction.width / extraction.height

    # Frames with no detected pose at all are legitimately all-NaN here;
    # fill_short_gaps interpolates them right after, so the nanmean warning
    # on those rows is expected noise, not a bug.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        hip_x = np.nanmean(kp[:, [LEFT_HIP, RIGHT_HIP], 0], axis=1)
        hip_y = np.nanmean(kp[:, [LEFT_HIP, RIGHT_HIP], 1], axis=1)
        shoulder_x = np.nanmean(kp[:, [LEFT_SHOULDER, RIGHT_SHOULDER], 0], axis=1)
        shoulder_y = np.nanmean(kp[:, [LEFT_SHOULDER, RIGHT_SHOULDER], 1], axis=1)

    hip_x = fill_short_gaps(hip_x, max_interp_gap_frames)
    hip_y = fill_short_gaps(hip_y, max_interp_gap_frames)
    torso_scale = float(np.nanmedian(np.hypot((shoulder_x - hip_x) * aspect, shoulder_y - hip_y)))

    window = max(1, int(round(smooth_seconds * fps)))
    hip_x_s = smooth(hip_x, window)
    hip_y_s = smooth(hip_y, window)

    floor_y = float(np.nanpercentile(hip_y_s, floor_percentile))
    on_wall_raw = hip_y_s < (floor_y - on_wall_margin)
    on_wall_raw = np.where(np.isnan(hip_y_s), False, on_wall_raw)

    min_true_run = max(1, int(round(min_attempt_seconds * fps)))
    bridge_false_run = max(1, int(round(bridge_gap_seconds * fps)))
    on_wall = clean_runs(on_wall_raw, min_true_run, bridge_false_run)

    dx = np.diff(hip_x_s, prepend=hip_x_s[0]) * aspect
    dy = np.diff(hip_y_s, prepend=hip_y_s[0])
    speed = np.hypot(dx, dy) * fps  # fraction-of-frame-height / second

    stall_speed_threshold = stall_speed_fraction * torso_scale
    min_stall_run = max(1, int(round(min_stall_seconds * fps)))

    attempts: list[Attempt] = []
    for i, j in scan_true_runs(on_wall):
        peak_frame = i + int(np.argmin(hip_y_s[i:j]))
        ascent_path_length = float(np.sum(np.hypot(dx[i + 1 : peak_frame + 1], dy[i + 1 : peak_frame + 1])))
        net_gain = max(0.0, float(hip_y_s[i] - hip_y_s[peak_frame]))
        efficiency = net_gain / ascent_path_length if ascent_path_length > 0 else 0.0

        limb_usage = compute_limb_usage(extraction, i, j, torso_scale)

        stalls = [
            StallEvent(start_frame=k, end_frame=m, start_time=k / fps, end_time=m / fps)
            for k, m in scan_true_runs(speed[i:j] < stall_speed_threshold, offset=i)
            if (m - k) >= min_stall_run
        ]

        attempts.append(
            Attempt(
                start_frame=i,
                end_frame=j,
                start_time=i / fps,
                end_time=j / fps,
                peak_frame=peak_frame,
                peak_time=peak_frame / fps,
                movement_efficiency=efficiency,
                net_vertical_gain=net_gain,
                ascent_path_length=ascent_path_length,
                limb_usage=limb_usage,
                stalls=stalls,
            )
        )

    hip_center = np.stack([hip_x_s, hip_y_s], axis=1)
    return SignalsResult(
        hip_center=hip_center,
        on_wall=on_wall,
        speed=speed,
        torso_scale=torso_scale,
        attempts=attempts,
    )
