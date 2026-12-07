"""Attempts, stalls, drops and movement efficiency, computed from hip motion."""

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
class DropEvent:
    """A fast descent off the wall: a fall or a jump down, which look the same here."""

    transition_frame: int
    transition_time: float
    # "measured", or "tracking_lost" when the climber vanished on the wall and was not next seen on it.
    confidence: str
    peak_drop_speed: float | None  # torso lengths per second


@dataclass
class Attempt:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    peak_frame: int
    peak_time: float
    # Measured from the start to the peak: climbers usually end near the ground,
    # so start-to-end displacement would be about 0.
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
    hip_center: np.ndarray  # (n, 2) normalized x,y; NaN where tracking was lost
    on_wall: np.ndarray  # (n,) bool
    speed: np.ndarray  # (n,) frame heights per second
    torso_scale: float
    attempts: list[Attempt]
    drops: list[DropEvent] = field(default_factory=list)


def _detect_drops(
    on_wall: np.ndarray,
    vy: np.ndarray,
    hip_y_s: np.ndarray,
    torso_scale: float,
    fps: float,
    drop_speed_fraction: float,
    drop_window_seconds: float,
) -> list[DropEvent]:
    window = max(1, int(round(drop_window_seconds * fps)))
    drops: list[DropEvent] = []
    for _, t in scan_true_runs(on_wall):
        if t == len(on_wall):
            continue
        nearby = vy[max(0, t - window) : t + window]
        nearby = nearby[~np.isnan(nearby)]
        peak = float(nearby.max()) / torso_scale if nearby.size else 0.0
        if peak > drop_speed_fraction:
            drops.append(DropEvent(t, t / fps, "measured", peak))
        elif np.isnan(hip_y_s[t]):
            tracked_later = np.flatnonzero(~np.isnan(hip_y_s[t:]))
            reappears_on_wall = tracked_later.size > 0 and on_wall[t + tracked_later[0]]
            if not reappears_on_wall:
                drops.append(DropEvent(t, t / fps, "tracking_lost", None))
    return drops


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
    drop_speed_fraction: float = 4.0,  # observed drops: 8.9 to 13.2
    drop_window_seconds: float = 1.0,
    max_tracking_loss_seconds: float = 3.0,
) -> SignalsResult:
    fps = extraction.fps
    kp = extraction.keypoints
    # Scales x to the same physical units as y (frame heights).
    aspect = extraction.width / extraction.height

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
    max_loss = int(round(max_tracking_loss_seconds * fps))
    for i, j in scan_true_runs(np.isnan(hip_y_s)):
        if 0 < i and j < len(hip_y_s) and j - i <= max_loss:
            on_wall_raw[i:j] = on_wall_raw[i - 1] and on_wall_raw[j]

    min_true_run = max(1, int(round(min_attempt_seconds * fps)))
    bridge_false_run = max(1, int(round(bridge_gap_seconds * fps)))
    on_wall = clean_runs(on_wall_raw, min_true_run, bridge_false_run)

    dx = np.diff(hip_x_s, prepend=hip_x_s[0]) * aspect
    dy = np.diff(hip_y_s, prepend=hip_y_s[0])
    speed = np.hypot(dx, dy) * fps

    stall_speed_threshold = stall_speed_fraction * torso_scale
    min_stall_run = max(1, int(round(min_stall_seconds * fps)))

    attempts: list[Attempt] = []
    for i, j in scan_true_runs(on_wall):
        peak_frame = i + int(np.nanargmin(hip_y_s[i:j]))
        # A straight line stands in for the path across any tracking loss.
        ascent = np.stack([hip_x_s[i : peak_frame + 1] * aspect, hip_y_s[i : peak_frame + 1]], axis=1)
        ascent = ascent[~np.isnan(ascent).any(axis=1)]
        ascent_path_length = float(np.linalg.norm(np.diff(ascent, axis=0), axis=1).sum())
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

    drops = _detect_drops(on_wall, dy * fps, hip_y_s, torso_scale, fps, drop_speed_fraction, drop_window_seconds)

    hip_center = np.stack([hip_x_s, hip_y_s], axis=1)
    return SignalsResult(
        hip_center=hip_center,
        on_wall=on_wall,
        speed=speed,
        torso_scale=torso_scale,
        attempts=attempts,
        drops=drops,
    )
