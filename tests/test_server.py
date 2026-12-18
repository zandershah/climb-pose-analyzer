from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from climb_pose_analyzer.landmarks import LEFT_SHOULDER, RIGHT_SHOULDER
from climb_pose_analyzer.replay.analyze import ClipAnalysis, WallPicture
from climb_pose_analyzer.replay.climber import Rest
from climb_pose_analyzer.replay.wall import Features
from climb_pose_analyzer.server import worker as w
from climb_pose_analyzer.server.app import create_app
from climb_pose_analyzer.server.store import DONE, FAILED, NEEDS_TAP, QUEUED, ClimberSummary, Store

FPS = 30.0
TORSO = 50.0
USER = {"Remote-User": "climber"}


def body(x: float, y: float) -> np.ndarray:
    k = np.zeros((33, 3))
    k[:, 0], k[:, 1], k[:, 2] = x, y, 0.9
    k[[LEFT_SHOULDER, RIGHT_SHOULDER], 1] = y - TORSO
    return k


def climb(n: int = 180, x: float = 300.0) -> np.ndarray:
    """Hips standing, climbing for 3 s, then dropping back to the mat."""
    y = np.full(n, 1000.0)
    up = np.arange(30, 120)
    y[up] = 1000 - (up - 30) * 6
    y[120:150] = np.linspace(y[119], 1000, 31)[1:]  # about 11 torsos a second, like a real fall
    return np.stack([np.full(n, x), y], 1)


def clip_of(tracks: list[np.ndarray], placed: float = 1.0) -> ClipAnalysis:
    n = len(tracks[0])
    people = np.full((n, 3, 33, 3), np.nan)
    for j, t in enumerate(tracks):
        for i in range(n):
            if np.isfinite(t[i, 0]):
                people[i, j] = body(*t[i])
    to_wall = np.tile(np.eye(3), (n, 1, 1))
    to_wall[int(n * placed) :] = np.nan
    return ClipAnalysis(np.arange(n) / FPS, (720, 1280), people, to_wall)


class FakeAnalyzer:
    """Returns the analysis registered for an uploaded file's first bytes."""

    def __init__(self):
        self.clips: dict[bytes, ClipAnalysis] = {}
        self.walls = 0
        self.trims: list[tuple[float, float | None]] = []

    def wall_picture(self, clip: Path) -> WallPicture:
        self.walls += 1
        return WallPicture(np.zeros((8, 8, 3), np.uint8), Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)))

    def analyze(self, clip: Path, picture: WallPicture, start: float = 0.0, end: float | None = None) -> ClipAnalysis:
        self.trims.append((start, end))
        key = clip.read_bytes()[:8]
        if key not in self.clips:
            raise RuntimeError("unreadable")
        return self.clips[key]


@pytest.fixture
def setup(tmp_path):
    store = Store(tmp_path / "data")
    analyzer = FakeAnalyzer()
    app = create_app(store, analyzer)
    with TestClient(app, headers=USER) as client:
        yield client, store, analyzer, app.state.worker


def upload(client, worker, problem_id: int, key: bytes, name: str = "IMG_1.mov") -> dict:
    r = client.post(f"/api/problems/{problem_id}/attempts", files={"file": (name, key + b"rest of the video")})
    assert r.status_code == 201, r.text
    worker.wait_idle()
    return client.get(f"/api/attempts/{r.json()['id']}").json()


def summary(hand_y: float, sent_like: bool = False) -> ClimberSummary:
    rests = [Rest("LH", 1.0, 2.0, np.array([100.0, hand_y]), 0.9)]
    return ClimberSummary(TORSO, 5.0, 4.0, [4.0], rests, 1.0)


class TestPeople:
    def test_a_duplicate_of_the_climber_counts_once(self):
        c = clip_of([climb(), climb() + [10, 5]])
        assert (w.distinct_people(c) == 1).all()

    def test_someone_walking_past_counts(self):
        other = np.full((180, 2), np.nan)
        other[50:150] = [600, 1000]
        c = clip_of([climb(), other])
        assert w.distinct_people(c)[60] == 2

    def test_alone_is_followed_without_asking(self):
        t, (x, y) = w.auto_seed(clip_of([climb()]))
        assert x == pytest.approx(300)

    def test_with_someone_else_it_asks(self):
        other = np.full((180, 2), np.nan)
        other[50:150] = [600, 1000]
        c = clip_of([climb(), other])
        assert w.auto_seed(c) is None
        assert 50 / FPS <= w.tap_time(c) < 150 / FPS


class TestBest:
    def test_highest_hand_hold_wins_and_a_send_beats_it(self, tmp_path):
        store = Store(tmp_path)
        p = store.add_problem("pink")
        ids = []
        for y in (500.0, 300.0, 400.0):
            a = store.add_attempt(p.id, "c.mov", ".mov")
            store.attempt_dir(a.id).mkdir(parents=True)
            store.save_climber(a.id, summary(y))
            store.set_status(a.id, DONE)
            ids.append(a.id)
        assert w.best_attempt(store, p.id).id == ids[1]
        assert w.best_attempt(store, p.id, other_than=ids[1]).id == ids[2]
        store.set_sent(ids[0], True)
        assert w.best_attempt(store, p.id).id == ids[0]

    def test_unfinished_attempts_are_left_out(self, tmp_path):
        store = Store(tmp_path)
        p = store.add_problem("pink")
        store.add_attempt(p.id, "c.mov", ".mov")
        assert w.best_attempt(store, p.id) is None


class TestApi:
    def test_login_header_is_required(self, setup):
        client, *_ = setup
        assert client.get("/api/problems", headers={"Remote-User": ""}).status_code == 401
        assert client.get("/api/problems").status_code == 200

    def test_without_login_check(self, tmp_path):
        app = create_app(Store(tmp_path), FakeAnalyzer(), user_header=None, start_worker=False)
        with TestClient(app) as client:
            assert client.get("/").status_code == 200

    def test_alone_in_the_picture_goes_straight_to_done(self, setup):
        client, store, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        a = upload(client, worker, p["id"], b"clip-one")
        assert a["status"] == DONE
        assert a["comparison"] is None
        assert a["end"] == pytest.approx(3.9, abs=0.3)
        assert store.wall_path(p["id"]).with_suffix(".npz").exists()

    def test_the_wall_picture_comes_from_the_first_clip_only(self, setup):
        client, store, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        upload(client, worker, p["id"], b"clip-one")
        b = upload(client, worker, p["id"], b"clip-one")
        assert analyzer.walls == 1
        assert b["comparison"]["reference"]["number"] == 1
        problem = client.get(f"/api/problems/{p['id']}").json()
        assert [x["number"] for x in problem["attempts"]] == [1, 2]

    def test_someone_else_in_the_picture_asks_which_one(self, setup):
        client, _, analyzer, worker = setup
        other = np.full((180, 2), np.nan)
        other[:] = [600, 1000]
        analyzer.clips[b"crowded!"] = clip_of([climb(), other])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        a = upload(client, worker, p["id"], b"crowded!")
        assert a["status"] == NEEDS_TAP
        assert a["tap"]["width"] == 720
        miss = client.post(f"/api/attempts/{a['id']}/tap", json={"t": 2.0, "x": 50, "y": 50})
        assert miss.status_code == 422
        assert client.get(f"/api/attempts/{a['id']}").json()["status"] == NEEDS_TAP
        hit = client.post(f"/api/attempts/{a['id']}/tap", json={"t": 2.0, "x": 300, "y": 640})
        assert hit.status_code == 200, hit.text
        assert hit.json()["status"] == DONE

    def test_a_clip_off_the_wall_fails_with_a_reason(self, setup):
        client, _, analyzer, worker = setup
        analyzer.clips[b"elsewher"] = clip_of([climb()], placed=0.2)
        p = client.post("/api/problems", json={"name": "pink"}).json()
        a = upload(client, worker, p["id"], b"elsewher")
        assert a["status"] == FAILED
        assert "20%" in a["reason"]

    def test_a_failed_first_clip_does_not_keep_its_wall_picture(self, setup):
        client, store, analyzer, worker = setup
        analyzer.clips[b"elsewher"] = clip_of([climb()], placed=0.2)
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        upload(client, worker, p["id"], b"elsewher")
        assert not store.wall_path(p["id"]).with_suffix(".npz").exists()
        assert upload(client, worker, p["id"], b"clip-one")["status"] == DONE
        assert analyzer.walls == 2
        upload(client, worker, p["id"], b"elsewher")
        assert store.wall_path(p["id"]).with_suffix(".npz").exists()

    def test_an_unreadable_clip_fails_and_the_next_one_still_runs(self, setup):
        client, _, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        bad = upload(client, worker, p["id"], b"garbage!")
        assert bad["status"] == FAILED and "unreadable" in bad["reason"]
        assert upload(client, worker, p["id"], b"clip-one")["status"] == DONE

    def test_only_videos_are_accepted(self, setup):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": "pink"}).json()
        r = client.post(f"/api/problems/{p['id']}/attempts", files={"file": ("notes.txt", b"hello")})
        assert r.status_code == 415

    def test_compare_with_another_attempt_and_mark_a_send(self, setup):
        client, _, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        ids = [upload(client, worker, p["id"], b"clip-one")["id"] for _ in range(3)]
        r = client.get(f"/api/attempts/{ids[2]}", params={"compare_with": ids[0]}).json()
        assert r["comparison"]["reference"]["id"] == ids[0]
        assert {c["id"] for c in r["choices"]} == {ids[0], ids[1]}
        assert client.get(f"/api/attempts/{ids[2]}", params={"compare_with": ids[2]}).status_code == 422
        client.post(f"/api/attempts/{ids[0]}/sent", json={"sent": True})
        assert client.get(f"/api/problems/{p['id']}").json()["best"] == ids[0]

    def test_frame_of_the_clip(self, setup, tmp_path):
        client, store, analyzer, worker = setup
        video = tmp_path / "v.mp4"
        out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (360, 640))
        for i in range(30):
            out.write(np.full((640, 360, 3), i * 8, np.uint8))
        out.release()
        data = video.read_bytes()
        analyzer.clips[data[:8]] = clip_of([climb()[:30]])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        r = client.post(f"/api/problems/{p['id']}/attempts", files={"file": ("v.mp4", data)})
        worker.wait_idle()
        img = client.get(f"/api/attempts/{r.json()['id']}/frame", params={"t": 0.5, "people": True})
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
        assert img.headers["x-frame-time"] == "0.500"
        assert client.get(f"/api/attempts/{r.json()['id']}/clip").content == data


def test_a_restart_queues_interrupted_attempts_again(tmp_path):
    store = Store(tmp_path)
    p = store.add_problem("pink")
    a = store.add_attempt(p.id, "c.mov", ".mov")
    store.attempt_dir(a.id).mkdir(parents=True)
    store.clip_path(a).write_bytes(b"clip-one and more")
    store.set_status(a.id, "analyzing")
    analyzer = FakeAnalyzer()
    analyzer.clips[b"clip-one"] = clip_of([climb()])
    worker = w.Worker(store, analyzer)
    worker.start()
    worker.wait_idle()
    worker.stop()
    assert store.attempt(a.id).status == DONE


def test_queued_is_set_before_processing(tmp_path):
    store = Store(tmp_path)
    p = store.add_problem("pink")
    a = store.add_attempt(p.id, "c.mov", ".mov")
    w.Worker(store, FakeAnalyzer()).submit(a.id)
    assert store.attempt(a.id).status == QUEUED


def test_the_player_timeline_comes_with_a_comparison(setup):
    client, _, analyzer, worker = setup
    analyzer.clips[b"clip-one"] = clip_of([climb()])
    p = client.post("/api/problems", json={"name": "pink"}).json()
    upload(client, worker, p["id"], b"clip-one")
    b = upload(client, worker, p["id"], b"clip-one")
    pl = b["comparison"]["player"]
    assert len(pl["reference"]) == len(pl["attempt"]) == round(pl["length"] / pl["step"]) + 1
    assert pl["reference"][-1] == pytest.approx(179 / FPS, abs=1e-3)
    assert 0 <= pl["opens"] <= pl["length"]


@pytest.mark.parametrize("a_on, b_on", [(6.0, 2.0), (2.0, 6.0)])
def test_the_player_opens_where_the_first_foot_leaves(a_on, b_on):
    from climb_pose_analyzer.replay.compare import Comparison, Split
    from climb_pose_analyzer.server.app import player_json

    hand = lambda t: Rest("LH", t, t + 1.0, np.array([100.0, 300.0]), 0.9)
    # The shared hand hold is at 1 s in the reference and 3 s in the attempt; the left foot goes
    # on 2 s later in both and stays on for a_on and b_on seconds.
    split = Split("LF", 3.0, 3.0 + a_on, 5.0, 5.0 + b_on, np.array([120.0, 500.0]))
    c = Comparison([(hand(1.0), hand(3.0))], split)
    ref, att = ClimberSummary(TORSO, 12.0, 11.0, [11.0], [], 1.0), ClimberSummary(TORSO, 14.0, 13.0, [13.0], [], 1.0)
    p = player_json(c, ref, att)
    i = round(p["opens"] / p["step"])
    leaves = min(a_on, b_on)
    assert p["reference"][i] == pytest.approx(3.0 + leaves, abs=0.06)
    assert p["attempt"][i] == pytest.approx(5.0 + leaves, abs=0.06)


def test_a_trim_is_passed_to_the_analysis_and_checked(setup):
    client, store, analyzer, worker = setup
    analyzer.clips[b"clip-one"] = clip_of([climb()])
    p = client.post("/api/problems", json={"name": "pink"}).json()
    files = {"file": ("IMG_1.mov", b"clip-one and more")}
    r = client.post(f"/api/problems/{p['id']}/attempts", files=files, data={"start": "12.5", "end": "40"})
    assert r.status_code == 201
    worker.wait_idle()
    assert analyzer.trims == [(12.5, 40.0)]
    assert store.attempt(r.json()["id"]).trim_start == 12.5
    bad = client.post(f"/api/problems/{p['id']}/attempts", files=files, data={"start": "10", "end": "5"})
    assert bad.status_code == 422


def test_frames_of_a_trimmed_analysis_come_from_the_right_place(setup, tmp_path):
    client, store, analyzer, worker = setup
    video = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (360, 640))
    for i in range(60):
        out.write(np.full((640, 360, 3), i * 4, np.uint8))
    out.release()
    data = video.read_bytes()
    # The analysis covers frames 30 to 59: its times start at 1 s.
    c = clip_of([climb()[:30]])
    c.times = c.times + 1.0
    c.first_frame = 30
    analyzer.clips[data[:8]] = c
    p = client.post("/api/problems", json={"name": "pink"}).json()
    r = client.post(f"/api/problems/{p['id']}/attempts", files={"file": ("v.mp4", data)}, data={"start": "1"})
    worker.wait_idle()
    img = client.get(f"/api/attempts/{r.json()['id']}/frame", params={"t": 1.0})
    frame = cv2.imdecode(np.frombuffer(img.content, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert abs(float(frame.mean()) - 120) < 6  # frame 30, not frame 0


def test_an_old_database_gains_the_trim_columns(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "replay.db")
    db.executescript(
        "CREATE TABLE problems (id INTEGER PRIMARY KEY, name TEXT NOT NULL, created TEXT NOT NULL);"
        "CREATE TABLE attempts (id INTEGER PRIMARY KEY, problem_id INTEGER NOT NULL, created TEXT NOT NULL, filename TEXT NOT NULL,"
        " ext TEXT NOT NULL, status TEXT NOT NULL, reason TEXT, sent INTEGER NOT NULL DEFAULT 0);"
        "INSERT INTO problems VALUES (1, 'pink', '2026-12-14');"
        "INSERT INTO attempts VALUES (1, 1, '2026-12-14', 'a.mov', '.mov', 'done', NULL, 0);"
    )
    db.commit()
    db.close()
    store = Store(tmp_path)
    a = store.attempt(1)
    assert a.status == DONE and a.trim_start is None
    assert store.add_attempt(1, "b.mov", ".mov", 3.0, 9.0).trim_end == 9.0


def test_an_old_climber_file_reads_with_its_start_at_zero():
    d = summary(300.0).to_json()
    del d["start"]
    assert ClimberSummary.from_json(d).start == 0.0


# The schema deployed at 5ff77b5, before problems had fields.
_SCHEMA_5FF77B5 = (
    "CREATE TABLE problems (id INTEGER PRIMARY KEY, name TEXT NOT NULL, created TEXT NOT NULL);"
    "CREATE TABLE attempts (id INTEGER PRIMARY KEY, problem_id INTEGER NOT NULL REFERENCES problems(id), created TEXT NOT NULL,"
    " filename TEXT NOT NULL, ext TEXT NOT NULL, status TEXT NOT NULL, reason TEXT, sent INTEGER NOT NULL DEFAULT 0,"
    " trim_start REAL, trim_end REAL);"
)


def test_a_deployed_database_keeps_everything_and_gains_problem_fields(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "replay.db")
    db.executescript(
        _SCHEMA_5FF77B5 + "INSERT INTO problems VALUES (1, 'pink roof', '2026-12-14T10:00:00+00:00');"
        "INSERT INTO problems VALUES (2, 'blue crimps', '2026-12-14T11:00:00+00:00');"
        "INSERT INTO problems VALUES (3, 'empty', '2026-12-15T09:00:00+00:00');"
        "INSERT INTO attempts VALUES (1, 1, '2026-12-14T10:05:00+00:00', 'IMG_1.mov', '.mov', 'done', NULL, 0, NULL, NULL);"
        "INSERT INTO attempts VALUES (2, 1, '2026-12-14T10:09:00+00:00', 'IMG_2.mov', '.mov', 'done', NULL, 0, 4.0, 30.0);"
        "INSERT INTO attempts VALUES (3, 2, '2026-12-14T11:05:00+00:00', 'IMG_3.mov', '.mov', 'done', NULL, 1, NULL, NULL);"
        "INSERT INTO attempts VALUES (4, 2, '2026-12-14T11:09:00+00:00', 'IMG_4.mov', '.mov', 'failed', 'off the wall', 0, NULL, NULL);"
    )
    db.commit()
    db.close()
    store = Store(tmp_path)
    assert [(p.id, p.status, p.grade, p.gym, p.wall) for p, _, _ in store.problems()] == [
        (3, "project", None, None, None),
        (1, "project", None, None, None),
        (2, "sent", None, None, None),
    ]
    assert [(a.id, a.status, a.sent, a.trim_start) for a in store.attempts(1)] == [(1, DONE, False, None), (2, DONE, False, 4.0)]
    assert [a.reason for a in store.attempts(2)] == [None, "off the wall"]
    # Opening it again changes nothing: a problem set back to project stays a project.
    store.update_problem(2, status="project")
    store._db.close()
    assert Store(tmp_path).problem(2).status == "project"


class TestProblemFields:
    def test_a_new_problem_is_a_project_with_no_fields(self, setup):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": " pink roof "}).json()
        assert (p["name"], p["status"], p["grade"], p["gym"], p["wall"], p["photo"]) == ("pink roof", "project", None, None, None, None)

    def test_fields_change_one_at_a_time_and_empty_clears(self, setup):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": "pink"}).json()
        url = f"/api/problems/{p['id']}"
        r = client.patch(url, json={"grade": " V6 ", "gym": "Gym A", "wall": "cave"})
        assert (r.json()["grade"], r.json()["gym"], r.json()["wall"]) == ("V6", "Gym A", "cave")
        r = client.patch(url, json={"status": "sent", "wall": ""})
        assert (r.json()["name"], r.json()["grade"], r.json()["wall"], r.json()["status"]) == ("pink", "V6", None, "sent")
        assert client.get(url).json()["status"] == "sent"
        assert client.get("/api/gyms").json() == ["Gym A"]

    @pytest.mark.parametrize("body", [{"name": " "}, {"name": None}, {"status": "done"}, {"status": None}, {"grade": "x" * 21}])
    def test_bad_changes_are_refused(self, setup, body):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": "pink"}).json()
        assert client.patch(f"/api/problems/{p['id']}", json=body).status_code == 422
        assert client.patch("/api/problems/99", json={"grade": "V1"}).status_code == 404

    def test_projects_come_first_then_the_most_recent(self, setup):
        client, *_ = setup
        a = client.post("/api/problems", json={"name": "a"}).json()
        b = client.post("/api/problems", json={"name": "b"}).json()
        c = client.post("/api/problems", json={"name": "c"}).json()
        client.patch(f"/api/problems/{c['id']}", json={"status": "sent"})
        listed = client.get("/api/problems").json()
        assert [p["name"] for p in listed] == ["b", "a", "c"]
        assert listed[0]["attempts"] == 0 and listed[0]["last"] == b["created"]

    def test_the_photo_is_a_small_copy_of_the_wall_picture(self, setup):
        client, store, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        assert client.get(f"/api/problems/{p['id']}/photo").status_code == 404
        # A wall picture as large as a phone's frame, put where the first clip's analysis puts it.
        upload(client, worker, p["id"], b"clip-one")
        cv2.imwrite(str(store.wall_path(p["id"]).with_suffix(".jpg")), np.full((2160, 3840, 3), 128, np.uint8))
        photo = client.get("/api/problems").json()[0]["photo"]
        r = client.get(photo)
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[1] == 192 and len(r.content) < 20_000
        assert "max-age" in r.headers["cache-control"]


def test_marking_an_attempt_sent_marks_its_problem_sent(setup):
    client, store, analyzer, worker = setup
    analyzer.clips[b"clip-one"] = clip_of([climb()])
    p = client.post("/api/problems", json={"name": "pink"}).json()
    a = upload(client, worker, p["id"], b"clip-one")
    client.post(f"/api/attempts/{a['id']}/sent", json={"sent": True})
    assert store.problem(p["id"]).status == "sent"
    client.post(f"/api/attempts/{a['id']}/sent", json={"sent": False})
    assert store.problem(p["id"]).status == "sent"


class TestNotes:
    def test_notes_about_the_problem_and_about_an_attempt(self, setup):
        client, store, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        a = upload(client, worker, p["id"], b"clip-one")
        url = f"/api/problems/{p['id']}/notes"
        r = client.post(url, json={"text": "  Can't hold the sloper with feet cut.  "})
        assert r.status_code == 201 and r.json()["text"] == "Can't hold the sloper with feet cut." and r.json()["attempt_id"] is None
        r = client.post(url, json={"text": "Left heel on the volume", "attempt_id": a["id"]})
        assert r.json()["attempt_number"] == 1
        notes = client.get(f"/api/problems/{p['id']}").json()["notes"]
        assert [n["text"] for n in notes] == ["Can't hold the sloper with feet cut.", "Left heel on the volume"]
        assert [n["text"] for n in client.get(f"/api/attempts/{a['id']}").json()["notes"]] == ["Left heel on the volume"]

    def test_a_note_is_edited_in_place_and_deleted(self, setup):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": "pink"}).json()
        n = client.post(f"/api/problems/{p['id']}/notes", json={"text": "heel"}).json()
        r = client.patch(f"/api/notes/{n['id']}", json={"text": "left heel"})
        assert r.json()["text"] == "left heel" and r.json()["created"] == n["created"]
        assert client.delete(f"/api/notes/{n['id']}").status_code == 204
        assert client.get(f"/api/problems/{p['id']}").json()["notes"] == []
        assert client.delete(f"/api/notes/{n['id']}").status_code == 404

    def test_bad_notes_are_refused(self, setup):
        client, store, analyzer, worker = setup
        analyzer.clips[b"clip-one"] = clip_of([climb()])
        p = client.post("/api/problems", json={"name": "pink"}).json()
        q = client.post("/api/problems", json={"name": "blue"}).json()
        other = upload(client, worker, q["id"], b"clip-one")
        url = f"/api/problems/{p['id']}/notes"
        assert client.post(url, json={"text": "   "}).status_code == 422
        assert client.post(url, json={"text": "x" * 5001}).status_code == 422
        assert client.post(url, json={"text": "hi", "attempt_id": other["id"]}).status_code == 422
        assert client.post("/api/problems/99/notes", json={"text": "hi"}).status_code == 404
        n = client.post(url, json={"text": "hi"}).json()
        assert client.patch(f"/api/notes/{n['id']}", json={"text": " "}).status_code == 422


def test_a_database_from_before_notes_gains_the_table(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "replay.db")
    db.executescript(_SCHEMA_5FF77B5 + "INSERT INTO problems VALUES (1, 'pink', '2026-12-14T10:00:00+00:00');")
    db.commit()
    db.close()
    store = Store(tmp_path)
    assert store.notes(1) == []
    assert store.add_note(1, "heel").text == "heel"


class TestNextTime:
    def test_one_next_time_note_per_problem(self, setup):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": "pink"}).json()
        q = client.post("/api/problems", json={"name": "blue"}).json()
        url = f"/api/problems/{p['id']}/notes"
        first = client.post(url, json={"text": "heel earlier", "next_time": True}).json()
        other = client.post(f"/api/problems/{q['id']}/notes", json={"text": "warm up more", "next_time": True}).json()
        plain = client.post(url, json={"text": "felt tired"}).json()
        assert first["next_time"] and not plain["next_time"]
        second = client.post(url, json={"text": "match the crimp", "next_time": True}).json()
        flags = {n["id"]: n["next_time"] for n in client.get(f"/api/problems/{p['id']}").json()["notes"]}
        assert flags == {first["id"]: False, plain["id"]: False, second["id"]: True}
        # Another problem's note is left alone.
        assert client.get(f"/api/problems/{q['id']}").json()["notes"][0]["id"] == other["id"]
        assert client.get(f"/api/problems/{q['id']}").json()["notes"][0]["next_time"]

    def test_marking_and_unmarking_keeps_the_text(self, setup):
        client, *_ = setup
        p = client.post("/api/problems", json={"name": "pink"}).json()
        a = client.post(f"/api/problems/{p['id']}/notes", json={"text": "heel"}).json()
        b = client.post(f"/api/problems/{p['id']}/notes", json={"text": "toe", "next_time": True}).json()
        r = client.patch(f"/api/notes/{a['id']}", json={"next_time": True}).json()
        assert r["next_time"] and r["text"] == "heel"
        assert not client.get(f"/api/problems/{p['id']}").json()["notes"][1]["next_time"]
        assert client.patch(f"/api/notes/{a['id']}", json={"next_time": False}).json()["next_time"] is False
        assert client.patch(f"/api/notes/{b['id']}", json={"text": "toe hook"}).json()["next_time"] is False
        assert client.patch(f"/api/notes/{a['id']}", json={"next_time": None, "text": "changed"}).status_code == 422
        assert client.get(f"/api/problems/{p['id']}").json()["notes"][0]["text"] == "heel"
        assert client.patch(f"/api/notes/{a['id']}", json={"text": None}).status_code == 422


def test_a_database_from_pr11_gains_the_next_time_flag(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "replay.db")
    db.executescript(
        _SCHEMA_5FF77B5 + "ALTER TABLE problems ADD COLUMN grade TEXT; ALTER TABLE problems ADD COLUMN gym TEXT;"
        "ALTER TABLE problems ADD COLUMN wall TEXT; ALTER TABLE problems ADD COLUMN status TEXT NOT NULL DEFAULT 'project';"
        "CREATE TABLE notes (id INTEGER PRIMARY KEY, problem_id INTEGER NOT NULL REFERENCES problems(id),"
        " attempt_id INTEGER REFERENCES attempts(id), created TEXT NOT NULL, text TEXT NOT NULL);"
        "INSERT INTO problems (id, name, created) VALUES (1, 'pink', '2026-12-14T10:00:00+00:00');"
        "INSERT INTO notes VALUES (1, 1, NULL, '2026-12-17T10:00:00+00:00', 'heel');"
    )
    db.commit()
    db.close()
    store = Store(tmp_path)
    assert [(n.text, n.next_time) for n in store.notes(1)] == [("heel", False)]
    assert store.set_next_time(1, True).next_time


def test_each_attempt_says_how_high_its_hands_got(setup):
    client, store, analyzer, worker = setup
    analyzer.clips[b"clip-one"] = clip_of([climb()])
    p = client.post("/api/problems", json={"name": "pink"}).json()
    a = upload(client, worker, p["id"], b"clip-one")
    store.save_climber(a["id"], summary(hand_y=240.0))
    cv2.imwrite(str(store.wall_path(p["id"]).with_suffix(".jpg")), np.zeros((960, 540, 3), np.uint8))
    assert client.get(f"/api/problems/{p['id']}").json()["attempts"][0]["high"] == pytest.approx(0.75)
    store.wall_path(p["id"]).with_suffix(".jpg").unlink()
    assert client.get(f"/api/problems/{p['id']}").json()["attempts"][0]["high"] is None


def test_no_hand_hold_means_no_height():
    s = summary(300.0)
    s.rests = [Rest("LF", 1.0, 2.0, np.array([100.0, 500.0]), 0.9)]
    assert w.highest_hand(s) is None
