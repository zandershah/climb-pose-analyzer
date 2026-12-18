import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from climb_pose_analyzer.server.app import create_app
from climb_pose_analyzer.server.light import Copier, ffmpeg_copier
from climb_pose_analyzer.server.store import Store

USER = {"Remote-User": "me"}


class FakeCopy:
    def __init__(self, fail: set[int] = frozenset()):
        self.made: list[int] = []
        self.fail = fail

    def __call__(self, src: Path, dst: Path) -> None:
        attempt_id = int(src.parent.name)
        self.made.append(attempt_id)
        if attempt_id in self.fail:
            raise RuntimeError("bad clip")
        dst.write_bytes(b"light " + src.read_bytes())


def store_with_clips(tmp_path, n: int) -> Store:
    store = Store(tmp_path / "data")
    p = store.add_problem("pink")
    for i in range(n):
        a = store.add_attempt(p.id, f"IMG_{i}.mov", ".mov")
        store.clip_path(a).parent.mkdir(parents=True)
        store.clip_path(a).write_bytes(b"clip %d" % i)
    return store


def test_existing_clips_are_copied_newest_first_and_only_once(tmp_path):
    store = store_with_clips(tmp_path, 3)
    store.light_path(2).write_bytes(b"made before")
    make = FakeCopy()
    copier = Copier(store, make, busy=lambda: False)
    copier.start()
    copier.wait_idle()
    assert make.made == [3, 1]
    assert store.light_path(1).read_bytes() == b"light clip 0"
    assert store.light_path(2).read_bytes() == b"made before"
    copier.submit(3)
    copier.wait_idle()
    assert make.made == [3, 1]
    copier.stop()


def test_copies_wait_while_an_analysis_runs(tmp_path):
    store = store_with_clips(tmp_path, 1)
    analysing = threading.Event()
    analysing.set()
    make = FakeCopy()
    copier = Copier(store, make, busy=analysing.is_set, idle_check_s=0.01)
    copier.start()
    threading.Event().wait(0.1)
    assert make.made == []
    analysing.clear()
    copier.wait_idle()
    assert make.made == [1]
    copier.stop()


def test_a_failed_copy_is_skipped_and_the_rest_go_on(tmp_path):
    store = store_with_clips(tmp_path, 2)
    make = FakeCopy(fail={2})
    copier = Copier(store, make, busy=lambda: False)
    copier.start()
    copier.wait_idle()
    assert make.made == [2, 1]
    assert not store.light_path(2).exists() and store.light_path(1).exists()
    copier.stop()


def test_without_ffmpeg_nothing_is_copied(tmp_path):
    store = store_with_clips(tmp_path, 1)
    copier = Copier(store, None, busy=lambda: False)
    copier.start()
    copier.submit(1)
    assert not store.light_path(1).exists()


def test_the_page_gets_the_light_copy_once_it_exists(tmp_path):
    store = store_with_clips(tmp_path, 1)
    app = create_app(store, analyzer=None, start_worker=False)
    with TestClient(app, headers=USER) as client:
        a = client.get("/api/problems/1").json()["attempts"][0]
        assert a["clip"] == "/api/attempts/1/clip"
        assert client.get("/api/attempts/1/clip?light=1").status_code == 404
        store.light_path(1).write_bytes(b"light")
        a = client.get("/api/problems/1").json()["attempts"][0]
        assert a["clip"] == "/api/attempts/1/clip?light=1"
        r = client.get(a["clip"])
        assert r.content == b"light" and r.headers["content-type"] == "video/mp4"
        assert client.get("/api/attempts/1/clip").content == b"clip 0"


def test_an_upload_is_queued_for_a_copy(tmp_path):
    made = []
    store = Store(tmp_path / "data")
    app = create_app(store, analyzer=None, start_worker=False, make_light_copy=lambda src, dst: made.append(src))
    with TestClient(app, headers=USER) as client:
        p = client.post("/api/problems", json={"name": "pink"}).json()
        client.post(f"/api/problems/{p['id']}/attempts", files={"file": ("IMG_1.mov", b"video")})
    # The worker was not started, so the copy is queued but not made.
    assert app.state.copier._queue.qsize() == 1


def write_video(path: Path, seconds: float = 2.0, fps: int = 30, size: tuple[int, int] = (320, 240)) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        frame = np.full((size[1], size[0], 3), (i * 4) % 255, np.uint8)
        out.write(frame)
    out.release()


def frame_times(ffmpeg: str, path: Path) -> list[float]:
    import subprocess

    ffprobe = str(Path(ffmpeg).with_name("ffprobe"))
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout  # fmt: skip
    return [float(line.strip(",")) for line in out.split()]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")
def test_ffmpeg_makes_a_small_copy_with_each_frame_at_its_own_time(tmp_path):
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    # Like some phone clips: frames at uneven times (the second one about 1 ms in), which an encoder
    # left to itself moves onto an even 30 fps grid.
    raw, src, dst = tmp_path / "raw.mp4", tmp_path / "clip.mp4", tmp_path / "play.mp4"
    write_video(raw, size=(1600, 900))
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", str(raw), "-vf", "setpts='if(eq(N,0),0,(N-0.75)/30/TB)'",
         "-fps_mode", "passthrough", "-c:v", "libx264", "-video_track_timescale", "1200", str(src)],
        check=True,
    )  # fmt: skip
    ffmpeg_copier(ffmpeg)(src, dst)
    v = cv2.VideoCapture(str(dst))
    assert (v.get(cv2.CAP_PROP_FRAME_WIDTH), v.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (1280, 720)
    before, after = frame_times(ffmpeg, src), frame_times(ffmpeg, dst)
    assert before[1] < 0.01  # uneven: an even 30 fps grid would put it at 0.033
    assert len(after) == len(before)
    assert max(abs(a - b) for a, b in zip(after, before)) < 0.002
    assert not (tmp_path / "play.part.mp4").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")
def test_ffmpeg_failure_leaves_nothing_behind(tmp_path):
    src, dst = tmp_path / "clip.mov", tmp_path / "play.mp4"
    src.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        ffmpeg_copier(shutil.which("ffmpeg"))(src, dst)
    assert not dst.exists() and not (tmp_path / "play.part.mp4").exists()


def test_ffmpeg_runs_at_the_lowest_priority_on_one_cpu():
    import os
    import subprocess

    from climb_pose_analyzer.server.light import _low_priority

    with subprocess.Popen(["sleep", "5"]) as p:
        _low_priority(p.pid)
        assert os.getpriority(os.PRIO_PROCESS, p.pid) == 19
        assert len(os.sched_getaffinity(p.pid)) == 1
        p.kill()
