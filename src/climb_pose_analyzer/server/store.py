"""Problems and attempts: their records in SQLite and their files on disk.

Layout under the data directory:

    replay.db
    problems/<id>/wall.jpg, wall.npz     the problem's wall picture, from its first attempt
    attempts/<id>/clip.<ext>             the uploaded clip, kept as sent
    attempts/<id>/play.mp4               a light copy of the clip for the phone (light.py)
    attempts/<id>/analysis.npz           poses and wall placement (the slow step)
    attempts/<id>/climber.json           the followed climber's rests, drops and end

Written notes are only in the database.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..replay.climber import Rest

QUEUED, ANALYZING, NEEDS_TAP, DONE, FAILED = "queued", "analyzing", "needs_tap", "done", "failed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS problems (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    created TEXT NOT NULL,
    grade TEXT,
    gym TEXT,
    wall TEXT,
    status TEXT NOT NULL DEFAULT 'project'
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY,
    problem_id INTEGER NOT NULL REFERENCES problems(id),
    created TEXT NOT NULL,
    filename TEXT NOT NULL,
    ext TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    sent INTEGER NOT NULL DEFAULT 0,
    trim_start REAL,
    trim_end REAL
);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY,
    problem_id INTEGER NOT NULL REFERENCES problems(id),
    attempt_id INTEGER REFERENCES attempts(id),
    created TEXT NOT NULL,
    text TEXT NOT NULL,
    next_time INTEGER NOT NULL DEFAULT 0
);
"""
# Columns added after the first version, for databases made before them.
_ADDED_COLUMNS = {
    "attempts": [("trim_start", "REAL"), ("trim_end", "REAL")],
    "problems": [("grade", "TEXT"), ("gym", "TEXT"), ("wall", "TEXT"), ("status", "TEXT NOT NULL DEFAULT 'project'")],
    "notes": [("next_time", "INTEGER NOT NULL DEFAULT 0")],
}
PROJECT, SENT = "project", "sent"
PROBLEM_FIELDS = ("name", "grade", "gym", "wall", "status")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Problem:
    id: int
    name: str
    created: str
    grade: str | None = None
    gym: str | None = None
    wall: str | None = None  # the part of the gym, such as "cave" or "slab"
    status: str = PROJECT


@dataclass
class Attempt:
    id: int
    problem_id: int
    created: str
    filename: str
    ext: str
    status: str
    reason: str | None
    sent: bool
    trim_start: float | None = None
    trim_end: float | None = None


@dataclass
class Note:
    """Written by the climber about a problem, or about one attempt at it."""

    id: int
    problem_id: int
    attempt_id: int | None
    created: str
    text: str
    next_time: bool = False  # the plan for the next session, shown first on the problem's page


@dataclass
class ClimberSummary:
    """What later steps need from a followed climber, small enough to keep as JSON."""

    torso: float
    duration: float
    end: float | None
    drops: list[float]
    rests: list[Rest]
    followed_fraction: float
    start: float = 0.0  # where the analysed part of the clip starts: later than 0 when trimmed

    def to_json(self) -> dict:
        return {
            "torso": self.torso,
            "duration": self.duration,
            "end": self.end,
            "drops": self.drops,
            "followed_fraction": self.followed_fraction,
            "start": self.start,
            "rests": [
                {"limb": r.limb, "start": r.start, "end": r.end, "x": float(r.xy[0]), "y": float(r.xy[1]), "visibility": _num(r.visibility)}
                for r in self.rests
            ],
        }

    @classmethod
    def from_json(cls, d: dict) -> ClimberSummary:
        rests = [
            Rest(r["limb"], r["start"], r["end"], np.array([r["x"], r["y"]]), float("nan") if r["visibility"] is None else r["visibility"])
            for r in d["rests"]
        ]
        return cls(d["torso"], d["duration"], d["end"], d["drops"], rests, d["followed_fraction"], d.get("start", 0.0))


def _num(v: float) -> float | None:
    return None if not np.isfinite(v) else float(v)


class Store:
    """Thread-safe: the web handlers and the worker share one store."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(root / "replay.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        added = set()
        for table, columns in _ADDED_COLUMNS.items():
            have = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
            for name, kind in columns:
                if name not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
                    added.add((table, name))
        if ("problems", "status") in added:
            # Problems from before the status: one with an attempt marked as a send was sent.
            self._db.execute(f"UPDATE problems SET status = '{SENT}' WHERE id IN (SELECT problem_id FROM attempts WHERE sent = 1)")
        self._db.commit()

    # Files

    def problem_dir(self, problem_id: int) -> Path:
        return self.root / "problems" / str(problem_id)

    def wall_path(self, problem_id: int) -> Path:
        """Without suffix: WallPicture adds .jpg and .npz."""
        return self.problem_dir(problem_id) / "wall"

    def attempt_dir(self, attempt_id: int) -> Path:
        return self.root / "attempts" / str(attempt_id)

    def clip_path(self, a: Attempt) -> Path:
        return self.attempt_dir(a.id) / f"clip{a.ext}"

    def light_path(self, attempt_id: int) -> Path:
        """The clip's light copy for playback (see light.py), if it has been made."""
        return self.attempt_dir(attempt_id) / "play.mp4"

    def analysis_path(self, attempt_id: int) -> Path:
        return self.attempt_dir(attempt_id) / "analysis.npz"

    def climber_path(self, attempt_id: int) -> Path:
        return self.attempt_dir(attempt_id) / "climber.json"

    def save_climber(self, attempt_id: int, summary: ClimberSummary) -> None:
        path = self.climber_path(attempt_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary.to_json()))
        tmp.replace(path)

    def load_climber(self, attempt_id: int) -> ClimberSummary | None:
        path = self.climber_path(attempt_id)
        return ClimberSummary.from_json(json.loads(path.read_text())) if path.exists() else None

    # Records

    def add_problem(self, name: str) -> Problem:
        with self._lock, self._db:
            cur = self._db.execute("INSERT INTO problems (name, created) VALUES (?, ?)", (name, _now()))
        return self.problem(cur.lastrowid)

    def problem(self, problem_id: int) -> Problem | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM problems WHERE id = ?", (problem_id,)).fetchone()
        return Problem(**row) if row else None

    def problems(self) -> list[tuple[Problem, int, str]]:
        """Each problem with its number of attempts and when it was last used (its newest attempt,
        or its creation). Projects first, then sent problems; most recently used first in each."""
        with self._lock:
            rows = self._db.execute(
                "SELECT p.*, COUNT(a.id) AS n, MAX(COALESCE(a.created, p.created)) AS last "
                "FROM problems p LEFT JOIN attempts a ON a.problem_id = p.id "
                f"GROUP BY p.id ORDER BY p.status = '{SENT}', last DESC, p.id DESC"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            n, last = d.pop("n"), d.pop("last")
            out.append((Problem(**d), n, last))
        return out

    def update_problem(self, problem_id: int, **fields: str | None) -> Problem | None:
        """Sets the given fields; an empty grade, gym or wall is stored as unknown."""
        unknown = set(fields) - set(PROBLEM_FIELDS)
        if unknown:
            raise ValueError(f"no such field: {', '.join(sorted(unknown))}")
        if not fields:
            return self.problem(problem_id)
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock, self._db:
            self._db.execute(f"UPDATE problems SET {cols} WHERE id = ?", (*fields.values(), problem_id))
        return self.problem(problem_id)

    def gyms(self) -> list[str]:
        """The gyms named so far, to offer when naming the next one."""
        with self._lock:
            rows = self._db.execute("SELECT DISTINCT gym FROM problems WHERE gym IS NOT NULL ORDER BY gym").fetchall()
        return [r["gym"] for r in rows]

    def add_attempt(
        self, problem_id: int, filename: str, ext: str, trim_start: float | None = None, trim_end: float | None = None
    ) -> Attempt:
        """Recorded as failed until the upload finishes and the worker takes it."""
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO attempts (problem_id, created, filename, ext, status, reason, trim_start, trim_end) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (problem_id, _now(), filename, ext, FAILED, "the upload did not finish", trim_start, trim_end),
            )
        return self.attempt(cur.lastrowid)

    def attempt(self, attempt_id: int) -> Attempt | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        return _attempt(row) if row else None

    def attempts(self, problem_id: int) -> list[Attempt]:
        """Oldest first, so the list numbers attempts in the order they were added."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM attempts WHERE problem_id = ? ORDER BY id", (problem_id,)).fetchall()
        return [_attempt(r) for r in rows]

    def all_attempts(self) -> list[Attempt]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM attempts ORDER BY id").fetchall()
        return [_attempt(r) for r in rows]

    def attempts_with_status(self, *statuses: str) -> list[Attempt]:
        q = ",".join("?" * len(statuses))
        with self._lock:
            rows = self._db.execute(f"SELECT * FROM attempts WHERE status IN ({q}) ORDER BY id", statuses).fetchall()
        return [_attempt(r) for r in rows]

    def set_status(self, attempt_id: int, status: str, reason: str | None = None) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE attempts SET status = ?, reason = ? WHERE id = ?", (status, reason, attempt_id))

    def set_sent(self, attempt_id: int, sent: bool) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE attempts SET sent = ? WHERE id = ?", (int(sent), attempt_id))


    def add_note(self, problem_id: int, text: str, attempt_id: int | None = None, next_time: bool = False) -> Note:
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO notes (problem_id, attempt_id, created, text) VALUES (?, ?, ?, ?)", (problem_id, attempt_id, _now(), text)
            )
            if next_time:
                self._set_next_time(problem_id, cur.lastrowid, True)
        return self.note(cur.lastrowid)

    def set_next_time(self, note_id: int, next_time: bool) -> Note | None:
        """A problem has at most one "next time" note: marking one unmarks the others."""
        n = self.note(note_id)
        if n is None:
            return None
        with self._lock, self._db:
            self._set_next_time(n.problem_id, note_id, next_time)
        return self.note(note_id)

    def _set_next_time(self, problem_id: int, note_id: int, next_time: bool) -> None:
        if next_time:
            self._db.execute("UPDATE notes SET next_time = 0 WHERE problem_id = ? AND id != ?", (problem_id, note_id))
        self._db.execute("UPDATE notes SET next_time = ? WHERE id = ?", (int(next_time), note_id))

    def note(self, note_id: int) -> Note | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM notes WHERE id = ?", (note_id,)).fetchone()
        return _note(row) if row else None

    def notes(self, problem_id: int) -> list[Note]:
        """Oldest first, like attempts."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM notes WHERE problem_id = ? ORDER BY id", (problem_id,)).fetchall()
        return [_note(r) for r in rows]

    def set_note_text(self, note_id: int, text: str) -> Note | None:
        """The note keeps its date: it stays where it was in the timeline."""
        with self._lock, self._db:
            self._db.execute("UPDATE notes SET text = ? WHERE id = ?", (text, note_id))
        return self.note(note_id)

    def delete_note(self, note_id: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM notes WHERE id = ?", (note_id,))


def _note(row: sqlite3.Row) -> Note:
    d = dict(row)
    d["next_time"] = bool(d["next_time"])
    return Note(**d)


def _attempt(row: sqlite3.Row) -> Attempt:
    d = dict(row)
    d["sent"] = bool(d["sent"])
    return Attempt(**d)
