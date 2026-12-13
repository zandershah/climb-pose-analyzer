"""Runs the replay analysis on the user's sample clips and checks it against tests/samples.toml.

Needs the clips in samples/ and the heavy pose model in models/, so it runs on devbox, not in CI.
Analyses are cached in output/replay/; --fresh redoes them. One clip is analysed at a time.
"""

from __future__ import annotations

import argparse
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from climb_pose_analyzer.replay.analyze import ClipAnalysis, WallPicture, analyze_clip, wall_picture_from
from climb_pose_analyzer.replay.climber import attempt_end, drops, follow, rests
from climb_pose_analyzer.replay.compare import compare

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "pose_landmarker_heavy.task"
CACHE = ROOT / "output" / "replay"
TIME_TOLERANCE = 0.6
MIN_PLACED = 0.95


def clip_path(name: str) -> Path:
    found = sorted((ROOT / "samples").glob(f"{name}.*"))
    if not found:
        raise FileNotFoundError(f"samples/{name}.* is missing")
    return found[0]


def wall_for(problem: str, spec: dict, fresh: bool) -> WallPicture:
    path = CACHE / f"wall_{problem}"
    if not fresh and path.with_suffix(".npz").exists():
        return WallPicture.load(path)
    pic = wall_picture_from(clip_path(spec["clip"]), spec["time"], MODEL)
    pic.save(path)
    return pic


def analysis_for(problem: str, name: str, picture: WallPicture, fresh: bool) -> ClipAnalysis:
    path = CACHE / f"{problem}_{name}.npz"
    if not fresh and path.exists():
        return ClipAnalysis.load(path)
    t = time.time()
    a = analyze_clip(clip_path(name), picture, MODEL)
    a.save(path)
    print(f"  analysed {name}: {len(a.people) / a.fps:.1f} s of video in {time.time() - t:.0f} s")
    return a


def near(found: list[float], t: float) -> bool:
    return any(abs(f - t) <= TIME_TOLERANCE for f in found)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("problems", nargs="*")
    args = p.parse_args()
    spec = tomllib.loads((ROOT / "tests" / "samples.toml").read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    failures, notes = [], []

    def check(ok: bool, what: str) -> None:
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")
        if not ok:
            failures.append(what)

    for problem, s in spec.items():
        if args.problems and problem not in args.problems:
            continue
        print(problem)
        picture = wall_for(problem, s["wall"], args.fresh)
        climbers, all_rests = {}, {}
        for name, c in s["clips"].items():
            a = analysis_for(problem, name, picture, args.fresh)
            check(a.placed_fraction >= MIN_PLACED, f"{name}: {a.placed_fraction:.0%} of frames placed on the wall")
            t, x, y = c["seed"]
            if x == 0 and y == 0:
                i = int(round(t * a.fps))
                found = np.flatnonzero(np.isfinite(a.people[i, :, 0, 0]))
                hips = a.people[i, found[0], [23, 24], :2].mean(0)
                x, y = float(hips[0]), float(hips[1])
            cl = follow(a, t, (x, y))
            climbers[name], all_rests[name] = cl, rests(cl)
            check(cl.followed_fraction >= 0.7, f"{name}: climber followed in {cl.followed_fraction:.0%} of frames")
            found = drops(cl)
            end = attempt_end(cl)
            if "end" in c:
                got = f"{end:.1f}" if end is not None else "none"
                check(end is not None and abs(end - c["end"]) <= TIME_TOLERANCE, f"{name}: attempt ends at {c['end']} s (got {got}; all drops {[round(f, 1) for f in found]})")
            for d in c.get("known_ends", []):
                if near(found, d):
                    notes.append(f"{name}: the end at {d} s, listed as missed, is now found")
        for cmp in s.get("compare", []):
            a, b = cmp["a"], cmp["b"]
            r = compare(all_rests[a], all_rests[b], (climbers[a].torso + climbers[b].torso) / 2)
            sp = r.split
            got = f"{sp.limb}, {sp.leaves_first} leaves at {sp.b_end if sp.leaves_first == 'b' else sp.a_end:.1f} s" if sp else "no split"
            ok = sp is not None and sp.limb == cmp["split_limb"] and sp.leaves_first == cmp["leaves"] and abs(sp.b_end - cmp["b_leaves_at"]) <= TIME_TOLERANCE
            check(ok, f"{a} vs {b}: split {cmp['split_limb']} leaving in {cmp['leaves']} at {cmp['b_leaves_at']} s (got {got})")
        for sh in s.get("shared_hands", []):
            a, b = sh["a"], sh["b"]
            rb = [r for r in all_rests[b] if r.start >= sh.get("b_from", 0)]
            r = compare(all_rests[a], rb, (climbers[a].torso + climbers[b].torso) / 2)
            check(len(r.shared_hands) >= sh["min"], f"{a} vs {b} from {sh.get('b_from', 0)} s: at least {sh['min']} shared hand holds (got {len(r.shared_hands)})")
    for n in notes:
        print("note:", n)
    print(f"{len(failures)} failed" if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
