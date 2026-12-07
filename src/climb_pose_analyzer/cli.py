"""Analyze a climbing video: writes an annotated copy and a JSON summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .extract import ExtractionResult, extract_keypoints
from .limb_usage import LimbUsage
from .overlay import render_ghost_view, render_overlay
from .signals import SignalsResult, compute_signals
from .tracking import reject_false_detections


def _summarize_limb_usage(limb_usage: LimbUsage) -> dict:
    return {
        "hand_asymmetry": round(limb_usage.hand_asymmetry, 3),
        "foot_asymmetry": round(limb_usage.foot_asymmetry, 3),
        "limbs": {
            name: {
                "path_length": round(stats.path_length, 4),
                "num_placements": stats.num_placements,
                "total_dwell_time": round(stats.total_dwell_time, 2),
            }
            for name, stats in limb_usage.limbs.items()
        },
    }


def _summarize(signals: SignalsResult) -> dict:
    return {
        "drops": [
            {
                "transition_time": round(d.transition_time, 2),
                "confidence": d.confidence,
                "peak_drop_speed": round(d.peak_drop_speed, 2) if d.peak_drop_speed is not None else None,
            }
            for d in signals.drops
        ],
        "num_attempts": len(signals.attempts),
        "attempts": [
            {
                "start_time": round(a.start_time, 2),
                "end_time": round(a.end_time, 2),
                "duration": round(a.duration, 2),
                "peak_time": round(a.peak_time, 2),
                "movement_efficiency": round(a.movement_efficiency, 3),
                "net_vertical_gain": round(a.net_vertical_gain, 4),
                "ascent_path_length": round(a.ascent_path_length, 4),
                "limb_usage": _summarize_limb_usage(a.limb_usage),
                "num_stalls": len(a.stalls),
                "stalls": [
                    {
                        "start_time": round(s.start_time, 2),
                        "end_time": round(s.end_time, 2),
                        "duration": round(s.duration, 2),
                    }
                    for s in a.stalls
                ],
            }
            for a in signals.attempts
        ],
    }


def run(video_path: Path, output_dir: Path, cache_keypoints: bool = True, ghost_view: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    cache_path = output_dir / f"{stem}_keypoints.npz"

    if cache_keypoints and cache_path.exists():
        extraction = ExtractionResult.load(cache_path)
    else:
        extraction = extract_keypoints(video_path)
        if cache_keypoints:
            extraction.save(cache_path)

    extraction = reject_false_detections(extraction)
    signals = compute_signals(extraction)

    overlay_path = output_dir / f"{stem}_overlay.mp4"
    render_overlay(video_path, extraction, signals, overlay_path)
    print(f"overlay video: {overlay_path}")

    if ghost_view:
        ghost_path = output_dir / f"{stem}_ghost.mp4"
        render_ghost_view(video_path, extraction, signals, ghost_path)
        print(f"ghost view:    {ghost_path}")

    summary = _summarize(signals)
    summary_path = output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"summary json:  {summary_path}")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="path to input climbing video")
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--no-cache", action="store_true", help="re-run pose extraction even if a cache exists")
    parser.add_argument(
        "--ghost",
        action="store_true",
        help="also render a side-by-side original-vs-skeleton-only view (doubles render time)",
    )
    args = parser.parse_args()

    run(args.video, args.output_dir, cache_keypoints=not args.no_cache, ghost_view=args.ghost)


if __name__ == "__main__":
    main()
