"""Limb usage asymmetry: which hand/foot moves more, and dwell time per placement.

Easy-tier signal from the project doc. Uses wrist position as the hand
reference point. For feet, ankle rather than foot-index (toe) -- tried
foot-index first since it's topologically closer to the actual foothold
contact point, but on real footage it almost never sustains a clean "still"
reading even during an obvious foot placement (toe wiggle during balance
micro-adjustments, both real motion and estimation noise, rarely drops below
threshold for a sustained 0.3s+). Ankle gave 2-3x as many clean placements at
identical thresholds and is still a reasonable proxy for "this foot is
parked on a hold."

Per-limb path_length/dwells use raw landmark position regardless of
MediaPipe's visibility score. But hand_asymmetry/foot_asymmetry are gated to
frames where BOTH limbs in the pair are confidently tracked (visibility >=
visibility_threshold): an occluded limb's position estimate doesn't go
missing, it goes jittery, and that jitter reads as extra "movement" -- a
camera angle that happens to occlude the left wrist more than the right
inflates the left wrist's apparent path length, which would corrupt the
exact left/right comparison this signal exists to produce. Gating only the
two-limb ratio (not each limb's own displayed path_length) means neither
side of the comparison is penalized for having fewer total frames -- both
use the identical frame subset.

Known limitation, not fixed here: dwell detection can fragment one real
placement into several when the hand briefly "releases" for a frame or two
mid-grip (measurement noise, not a real release). Tried bridging short False
gaps in the raw still-mask (same technique signals.py uses for attempt
segmentation) before concluding it doesn't apply here. The raw mask's
contiguous-True runs are overwhelmingly noise by count (measured on a real
attempt: 45-87 raw runs per limb, 90-95% of them 1-2 frames long, vs. 2-10
per limb that actually qualify as a dwell) -- any bridge value wide enough
to close real fragmentation gaps (~0.1-0.15s) also chains through that
noise and merges unrelated placements into implausible multi-second blobs
(confirmed up to 4.8s, almost certainly spanning 2+ real holds). A more
conservative variant -- only bridge a gap when both flanking runs already
independently qualify as dwells, so a blip can never rescue itself into a
chain -- was also tried and does behave safely (monotonic counts, no
runaway merges), but changes only 2 placements across all 4 limbs on real
data, because fixing the aspect-ratio/visibility/boundary issues above
already resolved most of the fragmentation this was meant to address.
Not worth the added code and tuning parameter for that remaining effect
size; left as a follow-up if a future clip shows it mattering more.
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
    # (right - left) / (right + left) path length, over frames where both
    # limbs are confidently tracked: positive favors the right limb,
    # negative the left, magnitude is how lopsided the usage was.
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
    """Limb usage over [start_frame, end_frame) -- pass an attempt's on-wall span."""
    fps = extraction.fps
    n_total = extraction.n_frames
    # x is normalized by width, y by height; for a non-square (portrait)
    # frame these are different physical distances per unit. Scaling dx by
    # this factor puts both axes in "fraction of frame height" units before
    # combining via hypot, matching the same fix in signals.py.
    aspect = extraction.width / extraction.height

    # Pull extra context on each side of the attempt's own frame range so (a)
    # the first real frame gets a genuine frame-to-frame delta rather than
    # the phantom zero np.diff's `prepend` would manufacture at the slice's
    # own edge, and (b) a short occlusion gap sitting right at the attempt
    # boundary can still interpolate using real data just outside the slice.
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
    limb_distance: dict[str, np.ndarray] = {}  # per-real-frame hypot(dx, dy), for the asymmetry gate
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

        # Gaps too long to interpolate stay NaN; nansum treats their
        # contribution as 0 rather than exploding the path length.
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
        both_visible = limb_visible[right_name] & limb_visible[left_name]
        right_path = float(np.nansum(limb_distance[right_name][both_visible]))
        left_path = float(np.nansum(limb_distance[left_name][both_visible]))
        total = right_path + left_path
        return (right_path - left_path) / total if total > 0 else 0.0

    hand_asym = pairwise_asymmetry("right_hand", "left_hand")
    foot_asym = pairwise_asymmetry("right_foot", "left_foot")

    return LimbUsage(limbs=limb_stats, hand_asymmetry=hand_asym, foot_asymmetry=foot_asym)
