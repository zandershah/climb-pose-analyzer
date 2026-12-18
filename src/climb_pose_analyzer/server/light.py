"""Light copies of clips, for playing on the phone over mobile data.

A clip as filmed is 1-3 MB a second (HEVC, 1080p or 4K). The copy is H.264 at most 1280 pixels
on its long side, without sound: a 20 s sample went from 25 MB to 2.6 MB. It keeps the clip's
timing, so the player can use it in place of the original. The analysis, the frames and the
download keep using the original.

Copies are made one at a time by ffmpeg, found on PATH, pinned to one CPU at the lowest priority,
and only while no analysis is running: a 20 s clip took 24 s of one core and 160 MB. The newest
attempts are copied first, and clips from before this existed are copied too.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .store import Store

log = logging.getLogger(__name__)

LONG_SIDE = 1280
TIMEOUT_S = 30 * 60
IDLE_CHECK_S = 5.0
_SCALE = f"scale='min({LONG_SIDE},iw)':'min({LONG_SIDE},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"

MakeCopy = Callable[[Path, Path], None]


def _low_priority(pid: int) -> None:
    """The analysis and the web server come first. Set from outside, just after ffmpeg starts:
    a preexec_fn is not safe in a process with threads."""
    try:
        os.setpriority(os.PRIO_PROCESS, pid, 19)
        os.sched_setaffinity(pid, sorted(os.sched_getaffinity(0))[-1:])
    except (OSError, AttributeError):  # the process has already ended, or not Linux
        pass


def ffmpeg_copier(ffmpeg: str) -> MakeCopy:
    def make(src: Path, dst: Path) -> None:
        part = dst.with_name(dst.stem + ".part" + dst.suffix)
        cmd = [
            ffmpeg, "-nostdin", "-loglevel", "error", "-y",
            "-threads", "1", "-i", str(src),
            "-map", "0:v:0", "-an", "-filter_threads", "1", "-vf", _SCALE,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
            # Each frame keeps its time from the clip: without this, frames are moved onto an even
            # grid, up to a frame late, and the side-by-side player would be out of step.
            "-enc_time_base", "demux",
            "-movflags", "+faststart", "-threads", "1",
            str(part),
        ]  # fmt: skip
        try:
            with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as p:
                _low_priority(p.pid)
                try:
                    _, err = p.communicate(timeout=TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    p.kill()
                    raise
            if p.returncode != 0:
                raise RuntimeError(f"ffmpeg failed ({p.returncode}): {err.decode(errors='replace').strip()[-500:]}")
            part.replace(dst)
        finally:
            part.unlink(missing_ok=True)

    return make


def find_ffmpeg() -> MakeCopy | None:
    path = shutil.which("ffmpeg")
    return ffmpeg_copier(path) if path else None


class Copier:
    """Makes the light copies in a background thread. busy() says when an analysis is running."""

    def __init__(self, store: Store, make: MakeCopy | None, busy: Callable[[], bool], idle_check_s: float = IDLE_CHECK_S):
        self.store = store
        self.make = make
        self.busy = busy
        self.idle_check_s = idle_check_s
        # Newest attempt first: the one the climber is about to watch.
        self._queue: queue.PriorityQueue[tuple[int, int]] = queue.PriorityQueue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Queues every clip without a copy, then starts the thread. Without ffmpeg, does nothing."""
        if self.make is None:
            log.warning("ffmpeg is not on PATH: clips play as filmed, with no light copies")
            return
        for a in self.store.all_attempts():
            self.submit(a.id)
        self._thread = threading.Thread(target=self._run, name="light-copies", daemon=True)
        self._thread.start()

    def submit(self, attempt_id: int) -> None:
        if self.make is not None:
            self._queue.put((-attempt_id, attempt_id))

    def stop(self) -> None:
        if self._thread is not None:
            self._queue.put((1, 0))  # after every real attempt: id 0 stops the thread
            self._thread.join()
            self._thread = None

    def wait_idle(self) -> None:
        """For tests: returns when every submitted clip has been handled."""
        self._queue.join()

    def _run(self) -> None:
        while True:
            _, attempt_id = self._queue.get()
            try:
                if attempt_id == 0:
                    return
                while self.busy():
                    time.sleep(self.idle_check_s)
                self._copy(attempt_id)
            except Exception:
                log.exception("light copy of attempt %s", attempt_id)
            finally:
                self._queue.task_done()

    def _copy(self, attempt_id: int) -> None:
        a = self.store.attempt(attempt_id)
        if a is None:
            return
        clip, light = self.store.clip_path(a), self.store.light_path(a.id)
        if light.exists() or not clip.exists():
            return
        started = time.monotonic()
        self.make(clip, light)
        log.info("light copy of attempt %s: %.0f s, %.1f MB", a.id, time.monotonic() - started, light.stat().st_size / 1e6)
