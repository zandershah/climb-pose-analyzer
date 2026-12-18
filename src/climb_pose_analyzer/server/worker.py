"""Processing attempts one at a time, in a background thread.

An attempt goes queued -> analyzing -> done, or stops at needs_tap when other people are in the
picture and the climber has to say which one they are, or at failed with a reason. The pose step
is the slow one (minutes per clip), so only one clip is analysed at a time: two at once would
double the memory and finish neither sooner.
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Protocol

import numpy as np

from ..landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from ..replay.analyze import ClipAnalysis, WallPicture, analyze_clip, wall_picture_from
from ..replay.climber import attempt_end, attempt_rests, drops, follow
from ..replay.compare import Comparison, compare, hand_rests
from .store import ANALYZING, DONE, FAILED, NEEDS_TAP, QUEUED, Attempt, ClimberSummary, Store

log = logging.getLogger(__name__)

MIN_PLACED = 0.5
# Asked "which one is you?" when two people are in the picture in more than this share of the
# frames where anyone is. A few frames of a second person, or a duplicate of the climber, should
# not interrupt.
CROWDED_FRACTION = 0.05


class Analyzer(Protocol):
    def wall_picture(self, clip: Path) -> WallPicture: ...

    def analyze(self, clip: Path, picture: WallPicture, start: float = 0.0, end: float | None = None) -> ClipAnalysis: ...


class PoseAnalyzer:
    """The real analysis, with the heavy MediaPipe model."""

    def __init__(self, model: Path):
        self.model = model

    def wall_picture(self, clip: Path) -> WallPicture:
        # The first frame: before the climb, so the climber is usually on the mat and the camera
        # zoomed out. People in it are masked out of its features.
        return wall_picture_from(clip, 0.0, self.model)

    def analyze(self, clip: Path, picture: WallPicture, start: float = 0.0, end: float | None = None) -> ClipAnalysis:
        return analyze_clip(clip, picture, self.model, start, end)


def _hips(people: np.ndarray) -> np.ndarray:
    """(..., 2) hips of each detection in the clip's own pixels."""
    return people[..., [LEFT_HIP, RIGHT_HIP], :2].mean(-2)


def distinct_people(clip: ClipAnalysis) -> np.ndarray:
    """(n_frames,) the number of people per frame, counting detections whose hips are within a
    torso of each other once: the model can return a second copy of the climber."""
    hips = _hips(clip.people)
    torso = np.linalg.norm(clip.people[..., [LEFT_SHOULDER, RIGHT_SHOULDER], :2].mean(-2) - hips, axis=-1)
    counts = np.zeros(len(hips), int)
    for i in range(len(hips)):
        kept: list[np.ndarray] = []
        for j in np.flatnonzero(np.isfinite(hips[i, :, 0])):
            if all(np.linalg.norm(hips[i, j] - k) > torso[i, j] for k in kept):
                kept.append(hips[i, j])
        counts[i] = len(kept)
    return counts


def auto_seed(clip: ClipAnalysis) -> tuple[float, tuple[float, float]] | None:
    """Where to start following when only one person is in the picture; None to ask."""
    counts = distinct_people(clip)
    placed = np.isfinite(clip.to_wall[:, 0, 0])
    seen = counts > 0
    if not (seen & placed).any() or (counts[seen] > 1).mean() > CROWDED_FRACTION:
        return None
    frames = np.flatnonzero((counts == 1) & placed)
    if len(frames) == 0:
        return None
    i = int(frames[len(frames) // 2])
    j = int(np.flatnonzero(np.isfinite(clip.people[i, :, 0, 0]))[0])
    x, y = _hips(clip.people[i, j])
    return float(clip.times[i]), (float(x), float(y))


def tap_time(clip: ClipAnalysis) -> float:
    """A good frame to ask "which one is you?": the most people in view, nearest the middle."""
    counts = distinct_people(clip)
    best = np.flatnonzero(counts == counts.max())
    middle = len(counts) / 2
    return float(clip.times[int(best[np.argmin(np.abs(best - middle))])])


def summarize(clip: ClipAnalysis, t: float, xy: tuple[float, float]) -> ClimberSummary:
    """Follows the climber from (t, xy) and keeps what the comparison needs. Raises ValueError
    when nobody is near the point."""
    c = follow(clip, t, xy)
    return ClimberSummary(
        c.torso, float(clip.times[-1]), attempt_end(c), drops(c), attempt_rests(c), c.followed_fraction, float(clip.times[0])
    )


def process(store: Store, analyzer: Analyzer, attempt_id: int) -> None:
    a = store.attempt(attempt_id)
    if a is None:
        return
    store.set_status(a.id, ANALYZING)
    wall = store.wall_path(a.problem_id)
    made_wall = False

    def drop_new_wall() -> None:
        # A wall picture from a clip that fails would make every later clip fail against it:
        # the next clip makes a new one instead.
        if made_wall:
            for suffix in (".jpg", ".npz"):
                wall.with_suffix(suffix).unlink(missing_ok=True)

    try:
        if wall.with_suffix(".npz").exists():
            picture = WallPicture.load(wall)
        else:
            picture = analyzer.wall_picture(store.clip_path(a))
            wall.parent.mkdir(parents=True, exist_ok=True)
            picture.save(wall)
            made_wall = True
        clip = analyzer.analyze(store.clip_path(a), picture, a.trim_start or 0.0, a.trim_end)
    except Exception as e:  # a clip that cannot be read must not stop the worker
        log.exception("attempt %s failed", a.id)
        drop_new_wall()
        store.set_status(a.id, FAILED, f"could not analyse the clip: {e}")
        return
    clip.save(store.analysis_path(a.id))
    if clip.placed_fraction < MIN_PLACED:
        drop_new_wall()
        store.set_status(
            a.id, FAILED, f"only {clip.placed_fraction:.0%} of the clip could be lined up with the wall picture: is it the same problem?"
        )
        return
    seed = auto_seed(clip)
    if seed is None:
        store.set_status(a.id, NEEDS_TAP)
        return
    finish(store, a.id, clip, *seed)


def finish(store: Store, attempt_id: int, clip: ClipAnalysis, t: float, xy: tuple[float, float]) -> None:
    """Follows the climber from a point and marks the attempt done. Raises ValueError when nobody
    is near it, leaving the attempt as it was."""
    summary = summarize(clip, t, xy)
    store.save_climber(attempt_id, summary)
    store.set_status(attempt_id, DONE)


def highest_hand(s: ClimberSummary) -> float | None:
    """How high the hands got: the y of the highest hand hold on the wall picture, in pixels.
    y grows downwards, so smaller is higher. None when no hand stayed on a hold."""
    hands = hand_rests(s.rests)
    return min(float(r.xy[1]) for r in hands) if hands else None


def best_attempt(store: Store, problem_id: int, other_than: int | None = None) -> Attempt | None:
    """The best attempt so far: a send if there is one, otherwise the one whose hands got
    highest on the wall. Newer wins a tie."""
    best, best_key = None, None
    for a in store.attempts(problem_id):
        if a.id == other_than or a.status != DONE:
            continue
        s = store.load_climber(a.id)
        if s is None:
            continue
        y = highest_hand(s)
        height = -np.inf if y is None else -y
        key = (a.sent, height, a.id)
        if best_key is None or key > best_key:
            best, best_key = a, key
    return best


def comparison(store: Store, reference: int, attempt: int) -> Comparison | None:
    ra, rb = store.load_climber(reference), store.load_climber(attempt)
    if ra is None or rb is None:
        return None
    return compare(ra.rests, rb.rests, (ra.torso + rb.torso) / 2)


class Worker:
    def __init__(self, store: Store, analyzer: Analyzer):
        self.store = store
        self.analyzer = analyzer
        self._queue: queue.Queue[int | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Starts the thread, first queueing what a restart interrupted."""
        for a in self.store.attempts_with_status(QUEUED, ANALYZING):
            self.store.set_status(a.id, QUEUED)
            self._queue.put(a.id)
        self._thread = threading.Thread(target=self._run, name="replay-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._queue.put(None)
            self._thread.join()
            self._thread = None

    def submit(self, attempt_id: int) -> None:
        self.store.set_status(attempt_id, QUEUED)
        self._queue.put(attempt_id)

    def wait_idle(self) -> None:
        """For tests: returns when every submitted attempt has been processed."""
        self._queue.join()

    def busy(self) -> bool:
        """True while an attempt is waiting or being analysed."""
        return self._queue.unfinished_tasks > 0

    def _run(self) -> None:
        while True:
            attempt_id = self._queue.get()
            try:
                if attempt_id is None:
                    return
                process(self.store, self.analyzer, attempt_id)
            except Exception:
                log.exception("attempt %s", attempt_id)
                self.store.set_status(attempt_id, FAILED, "an unexpected error stopped the analysis")
            finally:
                self._queue.task_done()
