"""One timeline for playing two attempts side by side in step.

The attempts are pinned together at anchors: moments that match, such as both hands arriving
on the same hold. Between two anchors both clips play at normal speed, and the one that gets
to the next anchor first waits there for the other. Before the first anchor both run up to
it together, and after the last both run on until their clips end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP = 0.05


@dataclass
class Timeline:
    times: np.ndarray  # (n,) timeline seconds, from 0 in steps of STEP
    a: np.ndarray  # (n,) clip time of attempt a at each timeline time
    b: np.ndarray  # (n,) clip time of attempt b

    @property
    def length(self) -> float:
        return float(self.times[-1])

    def first(self, clip_times: np.ndarray, t: float) -> float:
        """The first timeline time at which a clip (self.a or self.b) reaches clip time t."""
        return float(self.times[min(int(np.searchsorted(clip_times, t - 1e-9)), len(clip_times) - 1)])


def in_order(anchors: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Drops anchors that would make either clip run backwards, keeping the earliest."""
    out: list[tuple[float, float]] = []
    for a, b in sorted(anchors):
        if not out or (a > out[-1][0] and b > out[-1][1]):
            out.append((a, b))
    return out


def timeline(
    anchors: list[tuple[float, float]], a_length: float, b_length: float, step: float = STEP, a_from: float = 0.0, b_from: float = 0.0
) -> Timeline:
    """anchors: (time in a, time in b) pairs that should show at the same moment. a_from and
    b_from are where each clip's part to show starts: a trimmed clip shows from its trim."""
    pins = [(min(max(a, a_from), a_length), min(max(b, b_from), b_length)) for a, b in in_order(anchors)] or [(a_from, b_from)]
    # Segment edges on the timeline: the lead-in, each gap between pins, and the run-out.
    (a0, b0), (an, bn) = pins[0], pins[-1]
    edges = [max(a0 - a_from, b0 - b_from)]
    for (pa, pb), (qa, qb) in zip(pins, pins[1:]):
        edges.append(edges[-1] + max(qa - pa, qb - pb))
    total = edges[-1] + max(a_length - an, b_length - bn)
    # A whole number of steps, so the last sample shows both clips at their ends.
    t = np.arange(int(np.ceil(total / step - 1e-9)) + 1) * step
    a, b = np.empty_like(t), np.empty_like(t)
    lead = t <= edges[0]
    # Lead-in: both reach the first pin together, so the later-starting clip holds its first frame.
    a[lead] = np.maximum(a_from, a0 - (edges[0] - t[lead]))
    b[lead] = np.maximum(b_from, b0 - (edges[0] - t[lead]))
    for i, ((pa, pb), (qa, qb)) in enumerate(zip(pins, pins[1:])):
        seg = (t > edges[i]) & (t <= edges[i + 1])
        a[seg] = np.minimum(qa, pa + t[seg] - edges[i])
        b[seg] = np.minimum(qb, pb + t[seg] - edges[i])
    tail = t > edges[-1]
    a[tail] = np.minimum(a_length, an + t[tail] - edges[-1])
    b[tail] = np.minimum(b_length, bn + t[tail] - edges[-1])
    return Timeline(t, a, b)
