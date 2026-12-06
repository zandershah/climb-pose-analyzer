"""Easy/medium-tier detection signals, computed from hip-center motion only.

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
- fall detection: around each on-wall -> off-wall transition, either a
  measured downward-velocity spike or (when the camera lost tracking right
  at the transition, which real test footage shows happens often -- fast
  falls cause motion blur and can carry the climber out of frame) a
  lower-confidence flag that tracking was lost right when they left the
  wall. See FallEvent and _detect_falls below for why both paths exist.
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
class FallEvent:
    transition_frame: int  # frame of the on-wall -> off-wall transition
    transition_time: float
    # "measured": a downward-velocity spike cleared the threshold within the
    # window, so peak_drop_speed is a real number. "tracking_lost": no spike
    # was measurable because pose tracking dropped out right at the
    # transition (consistent with -- but not proof of -- a fast fall); flag
    # it for manual review rather than guessing a speed from unreliable data.
    confidence: str
    peak_drop_speed: float | None  # multiples of torso_scale per second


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
    falls: list[FallEvent] = field(default_factory=list)


def _detect_falls(
    on_wall: np.ndarray,
    vy: np.ndarray,
    hip_y_s: np.ndarray,
    torso_scale: float,
    fps: float,
    fall_speed_fraction: float,
    fall_window_seconds: float,
) -> list[FallEvent]:
    """Around each on-wall -> off-wall transition, look for a fall.

    Calibrated against real footage: a confirmed real fall (climber landing
    right after topping out, in a clip where tracking held up throughout)
    measured at 13.24x torso_scale/sec; two more confirmed falls on other
    clips measured 8.94x and 10.74x. `fall_speed_fraction` defaults well
    below that range so it still catches a somewhat gentler fall. Below
    threshold, we don't conclude "no fall" outright -- a genuinely fast fall
    can cause enough motion blur (or carry the climber out of frame) that
    pose tracking drops out for longer than fill_short_gaps' interpolation
    budget right at the transition, which is exactly when we most want a
    speed reading and least likely to get one. That gets flagged as a
    lower-confidence "tracking_lost" fall instead of silently reporting
    nothing.

    The tracking_lost path has its own false-positive mode, also confirmed on
    real footage: a big dynamic move (a committing reach to a far hold) can
    cause the same kind of tracking dropout a fast fall does -- extreme limb
    extension and motion blur defeat the pose model -- without the climber
    ever leaving the wall. One such case flagged a "fall" where hip position
    actually ended up *higher* on the wall after the dropout than before it.
    So before keeping a tracking_lost flag, we check net hip-height change
    using the nearest real samples flanking the transition, deliberately
    avoiding the gap itself: if the climber ended up level or higher, it
    reads as a dynamic move, not a fall, and gets dropped. If the gap runs
    off the end of the clip (no "after" sample exists at all), we can't rule
    a fall out, so it stays flagged. Caveat: `hip_y_s` is the already-smoothed
    signal (see `smooth()` in util.py), whose edge-padding convolution widens
    a raw NaN run by roughly half the smoothing window on each side and
    blends a few real frames into each boundary value -- so "nearest real
    sample" means nearest post-smoothing sample, a few frames further out
    than the literal raw tracking dropout, not a single untouched raw frame.
    Immaterial at the one real magnitude checked so far (a 0.21 swing against
    a ~0.15s smoothing window), but worth knowing if this gets recalibrated
    against a case with a much smaller swing.

    The before/after lookup anchors at the transition frame itself (walking
    outward until it hits real data), not at the extent of every NaN run
    touching the window. Found by review: when two separate dropouts fall in
    the same window with real tracked frames between them, merging their
    envelope into one gap compared the wrong samples -- an unrelated flicker
    well before the transition against the real post-transition reading,
    producing the opposite of the correct verdict. Anchoring at `t` instead
    means each direction's walk stops at the first real value it meets,
    which is always the sample actually adjacent to the transition.
    """
    window = max(1, int(round(fall_window_seconds * fps)))
    threshold = fall_speed_fraction * torso_scale
    nan_runs = scan_true_runs(np.isnan(hip_y_s))
    n = len(hip_y_s)

    def nearest_valid_before(idx: int) -> float | None:
        k = idx - 1
        while k >= 0 and np.isnan(hip_y_s[k]):
            k -= 1
        return float(hip_y_s[k]) if k >= 0 else None

    def nearest_valid_after(idx: int) -> float | None:
        k = idx
        while k < n and np.isnan(hip_y_s[k]):
            k += 1
        return float(hip_y_s[k]) if k < n else None

    falls: list[FallEvent] = []
    transitions = [i for i in range(1, len(on_wall)) if on_wall[i - 1] and not on_wall[i]]
    for t in transitions:
        lo, hi = max(0, t - window), min(len(vy), t + window)
        w = vy[lo:hi]
        peak = float(np.nanmax(w)) if np.any(~np.isnan(w)) else float("nan")
        if not np.isnan(peak) and peak > threshold:
            falls.append(FallEvent(t, t / fps, "measured", peak / torso_scale))
            continue

        if not any(i < hi and j > lo for i, j in nan_runs):
            continue
        before = nearest_valid_before(t)
        after = nearest_valid_after(t)
        if before is not None and after is not None and after <= before:
            continue
        falls.append(FallEvent(t, t / fps, "tracking_lost", None))

    return falls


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
    fall_speed_fraction: float = 4.0,
    fall_window_seconds: float = 1.0,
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

    falls = _detect_falls(on_wall, dy * fps, hip_y_s, torso_scale, fps, fall_speed_fraction, fall_window_seconds)

    hip_center = np.stack([hip_x_s, hip_y_s], axis=1)
    return SignalsResult(
        hip_center=hip_center,
        on_wall=on_wall,
        speed=speed,
        torso_scale=torso_scale,
        attempts=attempts,
        falls=falls,
    )
