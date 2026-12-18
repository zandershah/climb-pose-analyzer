"""The ghost replay web server: a JSON API and the phone page that uses it.

Login is left to a proxy in front (pocket-id on the homelab): every request must carry the
proxy's user header, or it is refused. The server listens on localhost by default, so only the
proxy can reach it.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import threading
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from typing import Literal

from pydantic import BaseModel, Field

from ..replay.analyze import ClipAnalysis
from ..replay.compare import Comparison
from ..replay.sync import STEP, timeline
from ..replay.video import frame_at
from . import worker as w
from .light import Copier, MakeCopy, find_ffmpeg
from .store import DONE, NEEDS_TAP, SENT, Attempt, ClimberSummary, Note, Problem, Store

VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".3gp", ".webm"}
MAX_UPLOAD_BYTES = 2 * 1024**3
_CHUNK = 1024 * 1024
# Opening a clip and decoding a frame takes about a second and a few hundred MB, so a strip of
# thumbnails requested all at once must not decode them all at once.
_decoding = threading.BoundedSemaphore(2)
# The problem list's photos: small, because the phone is often on mobile data.
THUMB_WIDTH = 192


class NewProblem(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class ProblemChange(BaseModel):
    """Only the fields sent are changed. An empty grade, gym or wall clears it."""

    name: str | None = Field(None, min_length=1, max_length=100)
    grade: str | None = Field(None, max_length=20)
    gym: str | None = Field(None, max_length=100)
    wall: str | None = Field(None, max_length=100)
    status: Literal["project", "sent"] | None = None


class NewNote(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    attempt_id: int | None = None
    next_time: bool = False


class NoteChange(BaseModel):
    """Only the fields sent are changed."""

    text: str | None = Field(None, min_length=1, max_length=5000)
    next_time: bool | None = None


class Tap(BaseModel):
    t: float
    x: float
    y: float


class Sent(BaseModel):
    sent: bool


def create_app(
    store: Store,
    analyzer: w.Analyzer,
    user_header: str | None = "Remote-User",
    start_worker: bool = True,
    make_light_copy: MakeCopy | None = None,
) -> FastAPI:
    """user_header=None turns the login check off, for running on one's own machine.
    make_light_copy=None makes no light copies: the phone plays clips as filmed."""
    worker = w.Worker(store, analyzer)
    copier = Copier(store, make_light_copy, busy=worker.busy)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            worker.start()
            copier.start()
        yield
        # The worker thread is a daemon: an analysis in progress is redone after a restart.

    app = FastAPI(title="Ghost replay", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.worker = worker
    app.state.copier = copier
    app.state.store = store

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        if user_header is not None and not request.headers.get(user_header, "").strip():
            return JSONResponse({"detail": "not logged in"}, status_code=401)
        return await call_next(request)

    def problem_or_404(problem_id: int) -> Problem:
        p = store.problem(problem_id)
        if p is None:
            raise HTTPException(404, "no such problem")
        return p

    def attempt_or_404(attempt_id: int) -> Attempt:
        a = store.attempt(attempt_id)
        if a is None:
            raise HTTPException(404, "no such attempt")
        return a

    def high(a: Attempt, wall_height: int | None) -> float | None:
        """How high the hands got, as a fraction of the wall picture's height from its bottom edge."""
        s = store.load_climber(a.id) if a.status == DONE and wall_height else None
        y = w.highest_hand(s) if s else None
        return None if y is None else round(min(max(1.0 - y / wall_height, 0.0), 1.0), 4)

    def note_or_404(note_id: int) -> Note:
        n = store.note(note_id)
        if n is None:
            raise HTTPException(404, "no such note")
        return n

    def note_text(text: str) -> str:
        text = text.strip()
        if not text:
            raise HTTPException(422, "the note is empty")
        return text

    def note_json(n: Note, nums: dict[int, int]) -> dict:
        return {
            "id": n.id,
            "problem_id": n.problem_id,
            "attempt_id": n.attempt_id,
            "attempt_number": nums.get(n.attempt_id),
            "created": n.created,
            "text": n.text,
            "next_time": n.next_time,
        }

    def numbers(problem_id: int) -> dict[int, int]:
        return {a.id: i + 1 for i, a in enumerate(store.attempts(problem_id))}

    def clip_url(a: Attempt) -> str:
        """The light copy once it exists, else the clip as filmed. The two have different
        addresses, so a player never mixes bytes of one with the other."""
        light = "?light=1" if store.light_path(a.id).exists() else ""
        return f"/api/attempts/{a.id}/clip{light}"

    def attempt_json(a: Attempt, number: int) -> dict:
        s = store.load_climber(a.id) if a.status == DONE else None
        return {
            "id": a.id,
            "number": number,
            "problem_id": a.problem_id,
            "created": a.created,
            "filename": a.filename,
            "status": a.status,
            "reason": a.reason,
            "sent": a.sent,
            "clip": clip_url(a),
            "duration": s.duration if s else None,
            "end": s.end if s else None,
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return resources.files(__package__).joinpath("static/index.html").read_text()

    def problem_json(p: Problem) -> dict:
        wall = store.wall_path(p.id).with_suffix(".jpg")
        # The photo's address changes when the wall picture does, so the phone can keep it.
        photo = f"/api/problems/{p.id}/photo?v={wall.stat().st_mtime_ns}" if wall.exists() else None
        return {
            "id": p.id,
            "name": p.name,
            "created": p.created,
            "grade": p.grade,
            "gym": p.gym,
            "wall": p.wall,
            "status": p.status,
            "photo": photo,
        }

    @app.get("/api/problems")
    def list_problems() -> list[dict]:
        return [problem_json(p) | {"attempts": n, "last": last} for p, n, last in store.problems()]

    @app.get("/api/gyms")
    def list_gyms() -> list[str]:
        return store.gyms()

    @app.post("/api/problems", status_code=201)
    def add_problem(body: NewProblem) -> dict:
        name = body.name.strip()
        if not name:
            raise HTTPException(422, "the name is empty")
        return problem_json(store.add_problem(name))

    @app.patch("/api/problems/{problem_id}")
    def change_problem(problem_id: int, body: ProblemChange) -> dict:
        problem_or_404(problem_id)
        fields = body.model_dump(exclude_unset=True)
        if "name" in fields:
            fields["name"] = (fields["name"] or "").strip()
            if not fields["name"]:
                raise HTTPException(422, "the name is empty")
        if fields.get("status", "") is None:
            raise HTTPException(422, "the status must be project or sent")
        for k in ("grade", "gym", "wall"):
            if k in fields:
                fields[k] = (fields[k] or "").strip() or None
        return problem_json(store.update_problem(problem_id, **fields))

    @app.get("/api/problems/{problem_id}/photo")
    def photo(problem_id: int) -> Response:
        """A small copy of the wall picture, made once and kept next to it."""
        problem_or_404(problem_id)
        wall = store.wall_path(problem_id).with_suffix(".jpg")
        thumb = store.problem_dir(problem_id) / "thumb.jpg"
        try:
            if not thumb.exists() or thumb.stat().st_mtime_ns < wall.stat().st_mtime_ns:
                img = cv2.imread(str(wall))
                if img is None:
                    raise FileNotFoundError(wall)
                if img.shape[1] > THUMB_WIDTH:
                    size = (THUMB_WIDTH, round(img.shape[0] * THUMB_WIDTH / img.shape[1]))
                    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if not ok:
                    raise HTTPException(500, "could not make the photo")
                tmp = thumb.with_name(f"thumb.{threading.get_ident()}.tmp")  # two requests may make it at once
                tmp.write_bytes(jpg.tobytes())
                tmp.replace(thumb)
        except FileNotFoundError:
            raise HTTPException(404, "the problem has no photo yet") from None
        return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=2592000"})

    @app.get("/api/problems/{problem_id}")
    def get_problem(problem_id: int) -> dict:
        p = problem_or_404(problem_id)
        attempts = store.attempts(p.id)
        nums = {a.id: i + 1 for i, a in enumerate(attempts)}
        best = w.best_attempt(store, p.id)
        wall_height = picture_height(store.wall_path(p.id).with_suffix(".jpg"))
        return problem_json(p) | {
            "best": best.id if best else None,
            "attempts": [attempt_json(a, nums[a.id]) | {"high": high(a, wall_height)} for a in attempts],
            "notes": [note_json(n, nums) for n in store.notes(p.id)],
        }

    @app.post("/api/problems/{problem_id}/notes", status_code=201)
    def add_note(problem_id: int, body: NewNote) -> dict:
        """A note about the problem, or about one of its attempts if attempt_id is given."""
        p = problem_or_404(problem_id)
        if body.attempt_id is not None:
            a = store.attempt(body.attempt_id)
            if a is None or a.problem_id != p.id:
                raise HTTPException(422, "the attempt is not one of this problem's")
        return note_json(store.add_note(p.id, note_text(body.text), body.attempt_id, body.next_time), numbers(p.id))

    @app.patch("/api/notes/{note_id}")
    def change_note(note_id: int, body: NoteChange) -> dict:
        n = note_or_404(note_id)
        fields = body.model_dump(exclude_unset=True)
        # Checked before anything is saved, so a refused change saves nothing.
        if "next_time" in fields and fields["next_time"] is None:
            raise HTTPException(422, "next_time must be true or false")
        text = note_text(fields["text"] or "") if "text" in fields else None
        if text is not None:
            store.set_note_text(n.id, text)
        if "next_time" in fields:
            store.set_next_time(n.id, fields["next_time"])
        return note_json(store.note(n.id), numbers(n.problem_id))

    @app.delete("/api/notes/{note_id}", status_code=204)
    def delete_note(note_id: int) -> Response:
        store.delete_note(note_or_404(note_id).id)
        return Response(status_code=204)

    @app.post("/api/problems/{problem_id}/attempts", status_code=201)
    def add_attempt(
        problem_id: int, file: UploadFile = File(...), start: float | None = Form(None), end: float | None = Form(None)
    ) -> dict:
        """start and end, in seconds, trim the part to analyse; the whole clip is kept."""
        p = problem_or_404(problem_id)
        name = Path(file.filename or "clip").name
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_SUFFIXES:
            raise HTTPException(415, f"not a video this app reads: {name}")
        if start is not None and start < 0 or end is not None and end <= (start or 0.0):
            raise HTTPException(422, "the trim must start at 0 s or later and end after it starts")
        a = store.add_attempt(p.id, name, ext, start, end)
        path = store.clip_path(a)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with path.open("wb") as out:
            while chunk := file.file.read(_CHUNK):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    shutil.rmtree(path.parent)
                    store.set_status(a.id, "failed", "the clip is over 2 GB")
                    raise HTTPException(413, "the clip is over 2 GB")
                out.write(chunk)
        worker.submit(a.id)
        copier.submit(a.id)
        return attempt_json(store.attempt(a.id), numbers(p.id)[a.id])

    def load_analysis(a: Attempt) -> ClipAnalysis:
        path = store.analysis_path(a.id)
        if not path.exists():
            raise HTTPException(409, "the clip has not been analysed yet")
        return ClipAnalysis.load(path)

    @app.get("/api/attempts/{attempt_id}")
    def get_attempt(attempt_id: int, compare_with: int | None = None) -> dict:
        a = attempt_or_404(attempt_id)
        nums = numbers(a.problem_id)
        out = attempt_json(a, nums[a.id])
        out["notes"] = [note_json(n, nums) for n in store.notes(a.problem_id) if n.attempt_id == a.id]
        if a.status in (NEEDS_TAP, DONE):
            clip = load_analysis(a)
            out["tap"] = {
                "t": w.tap_time(clip),
                "start": float(clip.times[0]),
                "duration": float(clip.times[-1]),
                "width": clip.size[0],
                "height": clip.size[1],
            }
        if a.status != DONE:
            return out
        s = store.load_climber(a.id)
        out["drops"] = s.drops
        if compare_with is not None:
            ref = store.attempt(compare_with)
            if ref is None or ref.problem_id != a.problem_id or ref.status != DONE or ref.id == a.id:
                raise HTTPException(422, "compare_with must be another finished attempt at the same problem")
        else:
            ref = w.best_attempt(store, a.problem_id, other_than=a.id)
        out["choices"] = [
            {"id": b.id, "number": nums[b.id], "sent": b.sent} for b in store.attempts(a.problem_id) if b.status == DONE and b.id != a.id
        ]
        if ref is None:
            out["comparison"] = None
            return out
        rs = store.load_climber(ref.id)
        c = w.comparison(store, ref.id, a.id)
        out["comparison"] = comparison_json(c, ref, nums[ref.id], rs.end)
        if out["comparison"] is not None:
            out["comparison"]["reference"]["clip"] = clip_url(ref)
            out["comparison"]["player"] = player_json(c, rs, s)
        return out

    @app.post("/api/attempts/{attempt_id}/tap")
    def tap(attempt_id: int, body: Tap) -> dict:
        a = attempt_or_404(attempt_id)
        if a.status not in (NEEDS_TAP, DONE):
            raise HTTPException(409, f"the attempt is {a.status}")
        clip = load_analysis(a)
        try:
            w.finish(store, a.id, clip, body.t, (body.x, body.y))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return attempt_json(store.attempt(a.id), numbers(a.problem_id)[a.id])

    @app.post("/api/attempts/{attempt_id}/sent")
    def mark_sent(attempt_id: int, body: Sent) -> dict:
        """A send also marks its problem sent. Taking the mark off leaves the problem as it is."""
        a = attempt_or_404(attempt_id)
        store.set_sent(a.id, body.sent)
        if body.sent:
            store.update_problem(a.problem_id, status=SENT)
        return attempt_json(store.attempt(a.id), numbers(a.problem_id)[a.id])

    @app.get("/api/attempts/{attempt_id}/frame")
    def frame(attempt_id: int, t: float, people: bool = False, width: int | None = None) -> Response:
        """The clip's frame at t seconds as a JPEG, with numbered boxes around each person if asked."""
        a = attempt_or_404(attempt_id)
        clip = load_analysis(a)
        i = clip.frame_at(t)
        try:
            with _decoding:
                img = frame_at(store.clip_path(a), clip.first_frame + i)
        except (RuntimeError, ValueError) as e:
            raise HTTPException(404, str(e)) from e
        if people:
            draw_people(img, clip.people[i])
        if width is not None and 16 <= width < img.shape[1]:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        # A finished clip's frames never change, so the phone can keep them.
        headers = {"X-Frame-Time": f"{clip.times[i]:.3f}", "Cache-Control": "private, max-age=86400"}
        return Response(jpg.tobytes(), media_type="image/jpeg", headers=headers)

    @app.get("/api/attempts/{attempt_id}/play")
    def play_url(attempt_id: int) -> dict:
        """Where to play the clip from, which changes when its light copy is made. A few bytes, so
        the page can ask while it waits for the copy."""
        return {"clip": clip_url(attempt_or_404(attempt_id))}

    @app.get("/api/attempts/{attempt_id}/clip")
    def clip_file(attempt_id: int, light: bool = False) -> FileResponse:
        """The clip as filmed, or with light=1 its light copy (see light.py)."""
        a = attempt_or_404(attempt_id)
        if light:
            path = store.light_path(a.id)
            if not path.exists():
                raise HTTPException(404, "the light copy is not made yet")
            return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, max-age=86400"})
        path = store.clip_path(a)
        if not path.exists():
            raise HTTPException(404, "the clip is missing")
        return FileResponse(path, filename=a.filename)

    return app


def player_json(c: Comparison, ref: ClimberSummary, att: ClimberSummary) -> dict:
    """The timeline that keeps the two clips in step, and where the player opens.

    The clips are pinned together where both hands arrive on a shared hold and where the split
    foot goes onto its hold. With nothing shared, they are pinned at their ends, so the falls
    line up; with neither, at their starts.
    """
    anchors = [(ra.start, rb.start) for ra, rb in c.shared_hands]
    if c.split is not None:
        anchors.append((c.split.a_start, c.split.b_start))
    if not anchors and ref.end is not None and att.end is not None:
        anchors = [(ref.end, att.end)]
    tl = timeline(anchors, ref.duration, att.duration, a_from=ref.start, b_from=att.start)
    sp = c.split
    if sp is not None:
        # Paused at the moment the first of the two feet leaves the hold.
        opens = tl.first(tl.b, sp.b_end) if sp.leaves_first == "b" else tl.first(tl.a, sp.a_end)
    elif att.end is not None:
        opens = max(0.0, tl.first(tl.b, att.end) - 2.0)
    else:
        opens = 0.0
    return {
        "step": STEP,
        "length": tl.length,
        "opens": opens,
        "reference": [round(float(v), 3) for v in tl.a],
        "attempt": [round(float(v), 3) for v in tl.b],
    }


def comparison_json(c: Comparison | None, ref: Attempt, ref_number: int, ref_end: float | None) -> dict | None:
    if c is None:
        return None
    sp = c.split
    return {
        "reference": {"id": ref.id, "number": ref_number, "sent": ref.sent, "end": ref_end},
        "shared_hands": [{"limb": ra.limb, "reference_t": ra.start, "attempt_t": rb.start} for ra, rb in c.shared_hands],
        "split": None
        if sp is None
        else {
            "limb": sp.limb,
            "reference_on": [sp.a_start, sp.a_end],
            "attempt_on": [sp.b_start, sp.b_end],
            "leaves_first": "reference" if sp.leaves_first == "a" else "attempt",
        },
    }


def picture_height(path: Path) -> int | None:
    """A JPEG's height in pixels, to within 8: decoded at an eighth of its size, which is fast."""
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8) if path.exists() else None
    return None if img is None else img.shape[0] * 8


def draw_people(img: np.ndarray, people: np.ndarray) -> None:
    for j, k in enumerate(people):
        xy = k[:, :2][np.isfinite(k[:, 0])]
        if len(xy) == 0:
            continue
        (x0, y0), (x1, y1) = xy.min(0).astype(int), xy.max(0).astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 255), 3)
        cv2.putText(img, str(j + 1), (x0 + 6, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3)


def main() -> None:
    import uvicorn

    root = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description="Serve the ghost replay phone page.")
    p.add_argument("--data-dir", type=Path, default=root / "data", help="where clips and results are kept (default: ./data)")
    p.add_argument("--model", type=Path, default=root / "models" / "pose_landmarker_heavy.task")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--user-header", default="Remote-User", help="the header the login proxy sets to the user's name")
    p.add_argument("--no-login", action="store_true", help="accept requests without the user header, for local use")
    args = p.parse_args()
    if not args.model.exists():
        p.error(f"the pose model is missing: {args.model} (see the README)")
    logging.basicConfig(level=logging.INFO)
    app = create_app(
        Store(args.data_dir), w.PoseAnalyzer(args.model), None if args.no_login else args.user_header, make_light_copy=find_ffmpeg()
    )
    uvicorn.run(app, host=args.host, port=args.port)
