"""Following one climber on the wall picture, and finding where hands and feet rest and when they drop."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from .analyze import ClipAnalysis

LIMBS = {"LH": (15, 17, 19), "RH": (16, 18, 20), "LF": (31,), "RF": (32,)}


@dataclass
class Climber:
    fps: float
    wall_xy: np.ndarray  # (n, 33, 2) on the wall picture, NaN where not followed
    visibility: np.ndarray  # (n, 33)
    torso: float  # torso length on the wall picture, in pixels
    pick: np.ndarray  # (n,) which detected person was followed, -1 for none

    @property
    def hips(self) -> np.ndarray:
        return self.wall_xy[:, [LEFT_HIP, RIGHT_HIP]].mean(1)

    @property
    def followed_fraction(self) -> float:
        return float((self.pick >= 0).mean())


@dataclass
class Rest:
    limb: str
    start: float
    end: float
    xy: np.ndarray
    visibility: float


def _on_wall(clip: ClipAnalysis) -> np.ndarray:
    n = len(clip.people)
    out = np.full((n, clip.people.shape[1], 33, 2), np.nan)
    for i in range(n):
        if not np.isfinite(clip.to_wall[i, 0, 0]):
            continue
        for j in range(clip.people.shape[1]):
            if np.isfinite(clip.people[i, j, 0, 0]):
                out[i, j] = cv2.perspectiveTransform(clip.people[i, j, :, :2].astype(np.float32)[None], clip.to_wall[i])[0]
    return out


def follow(clip: ClipAnalysis, seed_time: float, seed_xy: tuple[float, float]) -> Climber:
    """Follows the person nearest a tapped point by the continuity of their hips.

    seed_xy is in the clip's own pixels at seed_time. A lost climber is picked up again within a
    gate that widens with the time lost.
    """
    fps = clip.fps
    n = len(clip.people)
    xy = _on_wall(clip)
    hips = xy[:, :, [LEFT_HIP, RIGHT_HIP]].mean(2)
    torso = float(np.nanmedian(np.linalg.norm(xy[:, :, [LEFT_SHOULDER, RIGHT_SHOULDER]].mean(2) - hips, axis=2)))
    s = min(int(round(seed_time * fps)), n - 1)
    seed = cv2.perspectiveTransform(np.float32([[seed_xy]]), clip.to_wall[s])[0, 0]
    pick = np.full(n, -1)
    dist = np.linalg.norm(hips[s] - seed, axis=1)
    if not np.isfinite(dist).any():
        raise ValueError(f"nobody detected at {seed_time} s")
    pick[s] = int(np.nanargmin(dist))
    for order in (range(s + 1, n), range(s - 1, -1, -1)):
        last, lost = hips[s, pick[s]], 0
        for i in order:
            d = np.linalg.norm(hips[i] - last, axis=1)
            gate = torso * (0.6 + 4.0 * (lost + 1) / fps)
            if np.isfinite(d).any() and np.nanmin(d) < gate:
                pick[i] = int(np.nanargmin(d))
                last, lost = hips[i, pick[i]], 0
            else:
                lost += 1
    wall_xy = np.full((n, 33, 2), np.nan)
    vis = np.full((n, 33), np.nan)
    for i in np.flatnonzero(pick >= 0):
        wall_xy[i] = xy[i, pick[i]]
        vis[i] = clip.people[i, pick[i], :, 2]
    return Climber(fps, wall_xy, vis, torso, pick)


def _running_median(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, k | 1)
    padded = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.stack([padded[i : i + len(x)] for i in range(k)]), 0)


def rests(c: Climber, min_seconds: float = 0.3) -> list[Rest]:
    """Periods where a hand or foot stays within a small distance, merged when they return to one spot."""
    out: list[Rest] = []
    m = max(2, int(round(min_seconds * c.fps)))
    for limb, idx in LIMBS.items():
        pts = _running_median(c.wall_xy[:, list(idx)].mean(1), int(round(0.23 * c.fps)))
        found = []
        i = 0
        while i < len(pts) - m:
            k = i + m
            window = pts[i:k]
            if not np.isfinite(window).all() or np.linalg.norm(window - np.median(window, 0), axis=1).max() > 0.15 * c.torso:
                i += 1
                continue
            while k < len(pts) and np.isfinite(pts[k, 0]) and np.linalg.norm(pts[k] - np.median(pts[i:k], 0)) < 0.2 * c.torso:
                k += 1
            found.append([i, k, np.median(pts[i:k], 0)])
            i = k
        merged = []
        for f in found:
            if merged and np.linalg.norm(merged[-1][2] - f[2]) < 0.25 * c.torso and f[0] - merged[-1][1] < c.fps:
                merged[-1][1] = f[1]
            else:
                merged.append(f)
        for s, e, p in merged:
            with np.errstate(all="ignore"):
                v = float(np.nanmean(c.visibility[s:e, list(idx)])) if np.isfinite(c.visibility[s:e, list(idx)]).any() else float("nan")
            out.append(Rest(limb, s / c.fps, e / c.fps, p, v))
    return sorted(out, key=lambda r: r.start)


def drops(
    c: Climber,
    fall_torsos: float = 1.5,
    window_s: float = 0.5,
    high_torsos: float = 2.5,
    sideways_torsos: float = 1.5,
    settle_s: float = 3.0,
) -> list[float]:
    """Times the hips start to fall fast from near their highest point and land near the mat.

    The fall is measured against the next tracked position within one more window, because the
    climber can be hidden while falling. The climber must have been followed for part of the
    window before and must come down to within a torso of the lowest hips in the clip (the mat),
    unless the clip or the tracking ends during the fall.
    A mostly sideways move is rejected. These do not catch every jump of the follower to someone
    walking past, so an attempt's end is its last drop: see attempt_end.
    """
    hx, hy = c.hips[:, 0], c.hips[:, 1]
    n = len(hy)
    w = max(1, int(round(window_s * c.fps)))
    settle = int(round(settle_s * c.fps))
    if not np.isfinite(hy).any():
        return []
    high = np.nanpercentile(hy, 5)
    mat = np.nanpercentile(hy, 95)
    out: list[float] = []
    last = None
    for i in range(w, n - w):
        if not np.isfinite(hy[i]) or hy[i] > high + high_torsos * c.torso:
            continue
        later = [k for k in range(i + w, min(n, i + 2 * w)) if np.isfinite(hy[k])]
        if not later:
            continue
        k = later[0]
        if hy[k] - hy[i] <= fall_torsos * c.torso or abs(hx[k] - hx[i]) >= sideways_torsos * c.torso:
            continue
        if last is not None and i <= last + 2 * c.fps:
            last = i
            continue
        before = hy[i - w : i]
        after = hy[k : k + settle]
        followed = np.isfinite(before).mean() >= 0.25
        landed = np.flatnonzero(after > mat - c.torso)
        never_seen_again = not np.isfinite(hy[k + 1 :]).any()
        lands = len(landed) > 0 or never_seen_again
        if followed and lands:
            start = i
            for j in range(i + 1, k):
                if np.isfinite(hy[j]) and hy[j] <= hy[i] + 0.25 * c.torso:
                    start = j
            out.append(start / c.fps)
            last = i
    return out


def attempt_end(c: Climber) -> float | None:
    """When a one-attempt clip ends: its last drop. Earlier drops can be the follower briefly on
    someone walking past or a climber lowering into a crouch, and both have come before the real
    one in every test clip."""
    found = drops(c)
    return found[-1] if found else None
