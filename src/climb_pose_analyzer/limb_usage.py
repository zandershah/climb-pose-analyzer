"""How far each hand and foot moved, and how long it stayed still per placement.

Feet use the ankle landmark: the toe rarely holds still long enough to register a
placement. Placement counts are approximate, because noise can split one hold into
several. Bridging short gaps makes this worse by merging separate holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .extract import ExtractionResult
from .landmarks import LEFT_ANKLE, LEFT_WRIST, RIGHT_ANKLE, RIGHT_WRIST
from .util import fill_short_gaps, scan_true_runs, smooth

LIMB_LANDMARKS = {
    "left_hand": LEFT_WRIST,
    "right_hand": RIGHT_WRIST,
    "left_foot": LEFT_ANKLE,
    "right_foot": RIGHT_ANKLE,
}


@dataclass
class DwellEvent:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time


@dataclass
class LimbStats:
    path_length: float
    dwells: list[DwellEvent] = field(default_factory=list)

    @property
    def total_dwell_time(self) -> float:
        return sum(d.duration for d in self.dwells)

    @property
    def num_placements(self) -> int:
        return len(self.dwells)


@dataclass
class LimbUsage:
    limbs: dict[str, LimbStats]
    # (right - left) / (right + left) path length over frames where both are visible,
    # so it cannot be recomputed from the path lengths in limbs.
    hand_asymmetry: float
    foot_asymmetry: float


def compute_limb_usage(
    extraction: ExtractionResult,
    start_frame: int,
    end_frame: int,
    torso_scale: float,
    dwell_speed_fraction: float = 0.15,
    min_dwell_seconds: float = 0.3,
    smooth_seconds: float = 0.15,
    max_interp_gap_frames: int = 10,
    visibility_threshold: float = 0.5,
) -> LimbUsage:
    """Limb usage over [start_frame, end_frame)."""
    fps = extraction.fps
    n_total = extraction.n_frames
    # Scales x to the same physical units as y (frame heights).
    aspect = extraction.width / extraction.height

    # Padding gives the first frame a real delta and lets gaps at the edges interpolate.
    pad = max(1, max_interp_gap_frames)
    lo = max(0, start_frame - pad)
    hi = min(n_total, end_frame + pad)
    local_start = start_frame - lo
    n_real = end_frame - start_frame
    kp_padded = extraction.keypoints[lo:hi]

    window = max(1, int(round(smooth_seconds * fps)))
    speed_threshold = dwell_speed_fraction * torso_scale
    min_run = max(1, int(round(min_dwell_seconds * fps)))

    limb_stats: dict[str, LimbStats] = {}
    limb_distance: dict[str, np.ndarray] = {}
    limb_visible: dict[str, np.ndarray] = {}

    for name, idx in LIMB_LANDMARKS.items():
        x = fill_short_gaps(kp_padded[:, idx, 0].copy(), max_interp_gap_frames)
        y = fill_short_gaps(kp_padded[:, idx, 1].copy(), max_interp_gap_frames)
        x_s = smooth(x, window)
        y_s = smooth(y, window)

        dx_padded = np.diff(x_s, prepend=x_s[0]) * aspect
        dy_padded = np.diff(y_s, prepend=y_s[0])
        dx = dx_padded[local_start : local_start + n_real]
        dy = dy_padded[local_start : local_start + n_real]
        distance = np.hypot(dx, dy)

        path_length = float(np.nansum(distance))

        speed = distance * fps
        still = np.where(np.isnan(speed), False, speed < speed_threshold)
        dwells = [
            DwellEvent(start_frame=k, end_frame=m, start_time=k / fps, end_time=m / fps)
            for k, m in scan_true_runs(still, offset=start_frame)
            if (m - k) >= min_run
        ]

        limb_stats[name] = LimbStats(path_length=path_length, dwells=dwells)
        limb_distance[name] = distance
        visibility = kp_padded[local_start : local_start + n_real, idx, 3]
        limb_visible[name] = np.where(np.isnan(visibility), False, visibility >= visibility_threshold)

    def pairwise_asymmetry(right_name: str, left_name: str) -> float:
        # A hidden limb jitters, which would count as movement.
        both_visible = limb_visible[right_name] & limb_visible[left_name]
        right_path = float(np.nansum(limb_distance[right_name][both_visible]))
        left_path = float(np.nansum(limb_distance[left_name][both_visible]))
        total = right_path + left_path
        return (right_path - left_path) / total if total > 0 else 0.0

    hand_asym = pairwise_asymmetry("right_hand", "left_hand")
    foot_asym = pairwise_asymmetry("right_foot", "left_foot")

    return LimbUsage(limbs=limb_stats, hand_asymmetry=hand_asym, foot_asymmetry=foot_asym)
