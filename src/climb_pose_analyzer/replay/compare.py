"""Comparing two attempts: the hand holds they share in order, and where they split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .climber import Rest

SAME_HOLD_TORSOS = 0.5


@dataclass
class Split:
    limb: str
    a_start: float
    a_end: float
    b_start: float
    b_end: float
    xy: np.ndarray

    @property
    def leaves_first(self) -> str:
        return "a" if self.a_end - self.a_start < self.b_end - self.b_start else "b"


@dataclass
class Comparison:
    shared_hands: list[tuple[Rest, Rest]]
    split: Split | None


def hand_rests(rs: list[Rest]) -> list[Rest]:
    return [r for r in rs if r.limb in ("LH", "RH") and r.visibility > 0.4 and r.end - r.start > 0.5]


def shared_sequence(a: list[Rest], b: list[Rest], radius: float) -> list[tuple[int, int]]:
    """Longest run of rests, in order, by the same limb within radius of each other."""

    def same(i: int, j: int) -> bool:
        return a[i].limb == b[j].limb and np.linalg.norm(a[i].xy - b[j].xy) < radius

    n, m = len(a), len(b)
    table = np.zeros((n + 1, m + 1), int)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            table[i, j] = 1 + table[i + 1, j + 1] if same(i, j) else max(table[i + 1, j], table[i, j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if same(i, j):
            out.append((i, j))
            i, j = i + 1, j + 1
        elif table[i + 1, j] >= table[i, j + 1]:
            i += 1
        else:
            j += 1
    return out


def _extent(rs: list[Rest], first: Rest, radius: float) -> float:
    """How long a foot stays on one spot, following rests that continue near the last one."""
    end, xy = first.end, first.xy
    for r in rs:
        if r.limb == first.limb and r.start >= first.start and r.start - end < 0.7 and np.linalg.norm(r.xy - xy) < radius:
            end, xy = max(end, r.end), r.xy
    return end


def find_split(a: list[Rest], b: list[Rest], after_a: float, after_b: float, radius: float) -> Split | None:
    """The first time after the last shared hand hold that a foot leaves a shared foothold in one
    attempt while it stays on in the other."""
    best = None
    for x in a:
        for y in b:
            if x.limb != y.limb or x.limb not in ("LF", "RF") or x.start < after_a or y.start < after_b:
                continue
            if min(x.visibility, y.visibility) < 0.3 or np.linalg.norm(x.xy - y.xy) > radius:
                continue
            ea, eb = _extent(a, x, radius), _extent(b, y, radius)
            if abs((ea - x.start) - (eb - y.start)) < 0.7:
                continue
            leaves = min(ea - after_a, eb - after_b)
            if best is None or leaves < best[0]:
                best = (leaves, Split(x.limb, x.start, ea, y.start, eb, (x.xy + y.xy) / 2))
    return best[1] if best else None


def compare(a: list[Rest], b: list[Rest], torso: float) -> Comparison:
    """Compares the rests of two attempts, normally from climber.attempt_rests.

    The result can depend on the order when one hold matches several rests, so pass the attempt
    being compared against (the best so far) as a and the new attempt as b.
    """
    radius = SAME_HOLD_TORSOS * torso
    ha, hb = hand_rests(a), hand_rests(b)
    pairs = shared_sequence(ha, hb, radius)
    shared = [(ha[i], hb[j]) for i, j in pairs]
    split = find_split(a, b, shared[-1][0].start, shared[-1][1].start, radius) if shared else None
    return Comparison(shared, split)
