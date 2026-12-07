"""Render the skeleton + climbing-specific overlay back onto the source video."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from .extract import ExtractionResult
from .landmarks import LEFT_ANKLE, LEFT_HIP, RIGHT_ANKLE, RIGHT_HIP
from .signals import FallEvent, SignalsResult

POSE_CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]

SKELETON_COLOR = (80, 220, 80)  # BGR
JOINT_COLOR = (0, 140, 255)
HIPS_OFFSET_COLOR = (255, 80, 255)
COM_TRAIL_COLOR = (255, 220, 0)
STALL_BANNER_COLOR = (0, 0, 220)
FALL_BANNER_COLOR = (0, 0, 255)  # measured: confident, drawn solid red
FALL_UNCERTAIN_BANNER_COLOR = (0, 210, 255)  # tracking_lost: flagged, not confirmed
ON_WALL_DOT_COLOR = (0, 220, 0)
OFF_WALL_DOT_COLOR = (120, 120, 120)

MIN_VISIBILITY = 0.3
COM_TRAIL_SECONDS = 1.5
# How long the fall banner stays up after the triggering transition -- falls
# are a single instant (an on-wall -> off-wall transition), not a sustained
# span like a stall, so without a hold time a coach scrubbing/playing the
# video could blink past it in a single frame.
FALL_MARKER_SECONDS = 1.5
GHOST_DIM_FACTOR = 0.25  # how much of the original frame shows through "faintly under" the skeleton


def _to_px(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    return int(round(x * width)), int(round(y * height))


def _draw_skeleton(frame: np.ndarray, kp_frame: np.ndarray, width: int, height: int) -> None:
    visible = kp_frame[:, 3] >= MIN_VISIBILITY
    for a, b in POSE_CONNECTIONS:
        if not (visible[a] and visible[b]):
            continue
        pa = _to_px(kp_frame[a, 0], kp_frame[a, 1], width, height)
        pb = _to_px(kp_frame[b, 0], kp_frame[b, 1], width, height)
        cv2.line(frame, pa, pb, SKELETON_COLOR, 2, cv2.LINE_AA)
    for i in range(kp_frame.shape[0]):
        if not visible[i]:
            continue
        p = _to_px(kp_frame[i, 0], kp_frame[i, 1], width, height)
        cv2.circle(frame, p, 3, JOINT_COLOR, -1, cv2.LINE_AA)


def _draw_hip_offset(frame: np.ndarray, kp_frame: np.ndarray, width: int, height: int) -> None:
    """Horizontal offset between hip center and foot (base of support) center."""
    vis = kp_frame[:, 3]
    if vis[LEFT_HIP] < MIN_VISIBILITY or vis[RIGHT_HIP] < MIN_VISIBILITY:
        return
    if vis[LEFT_ANKLE] < MIN_VISIBILITY or vis[RIGHT_ANKLE] < MIN_VISIBILITY:
        return

    hip_x = (kp_frame[LEFT_HIP, 0] + kp_frame[RIGHT_HIP, 0]) / 2
    hip_y = (kp_frame[LEFT_HIP, 1] + kp_frame[RIGHT_HIP, 1]) / 2
    foot_x = (kp_frame[LEFT_ANKLE, 0] + kp_frame[RIGHT_ANKLE, 0]) / 2

    hip_px = _to_px(hip_x, hip_y, width, height)
    foot_marker_px = _to_px(foot_x, hip_y, width, height)
    cv2.line(frame, hip_px, foot_marker_px, HIPS_OFFSET_COLOR, 2, cv2.LINE_AA)
    cv2.circle(frame, foot_marker_px, 5, HIPS_OFFSET_COLOR, 2, cv2.LINE_AA)


def _draw_com_trail(frame: np.ndarray, hip_history: list[tuple[int, int]]) -> None:
    n = len(hip_history)
    if n < 2:
        return
    for idx in range(1, n):
        age_fraction = idx / n  # 0 = oldest, 1 = newest
        fade = 0.25 + 0.75 * age_fraction
        color = tuple(int(c * fade) for c in COM_TRAIL_COLOR)
        thickness = 1 if age_fraction < 0.5 else 2
        cv2.line(frame, hip_history[idx - 1], hip_history[idx], color, thickness, cv2.LINE_AA)


def _draw_status(frame: np.ndarray, on_wall: bool, is_stalled: bool, attempt_idx: int | None) -> None:
    dot_color = ON_WALL_DOT_COLOR if on_wall else OFF_WALL_DOT_COLOR
    cv2.circle(frame, (30, 30), 10, dot_color, -1, cv2.LINE_AA)
    label = f"attempt {attempt_idx + 1}" if (on_wall and attempt_idx is not None) else "off wall"
    cv2.putText(frame, label, (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if is_stalled:
        cv2.putText(frame, "STALL", (50, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, STALL_BANNER_COLOR, 2, cv2.LINE_AA)


def _draw_fall_banner(frame: np.ndarray, fall: FallEvent) -> None:
    if fall.confidence == "measured":
        label = f"FALL ({fall.peak_drop_speed:.1f}x)"
        color = FALL_BANNER_COLOR
    else:
        label = "FALL? (tracking lost)"
        color = FALL_UNCERTAIN_BANNER_COLOR
    cv2.putText(frame, label, (50, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


class _AnnotationState:
    """Precomputed per-frame lookups + the mutable hip-trail history.

    Shared between render_overlay and render_ghost_view so both draw
    identical annotations -- they differ only in what base image those
    annotations land on, not in the annotation logic itself.
    """

    def __init__(self, signals: SignalsResult, fps: float) -> None:
        self.attempt_for_frame: dict[int, int] = {}
        self.stall_frames: set[int] = set()
        for idx, attempt in enumerate(signals.attempts):
            for f in range(attempt.start_frame, attempt.end_frame):
                self.attempt_for_frame[f] = idx
            for stall in attempt.stalls:
                self.stall_frames.update(range(stall.start_frame, stall.end_frame))

        fall_marker_frames = max(1, int(round(FALL_MARKER_SECONDS * fps)))
        self.fall_for_frame: dict[int, FallEvent] = {}
        for fall in signals.falls:
            # Known limitation: two falls within FALL_MARKER_SECONDS of each
            # other would have the later one overwrite the earlier one's
            # banner frames here, cutting the first banner short. Not worth
            # guarding for v0 -- falls that close together are unusual.
            for f in range(fall.transition_frame, fall.transition_frame + fall_marker_frames):
                self.fall_for_frame[f] = fall

        self.trail_len = max(1, int(round(COM_TRAIL_SECONDS * fps)))
        self.hip_history: list[tuple[int, int]] = []


def _annotate_frame(
    frame: np.ndarray,
    frame_idx: int,
    extraction: ExtractionResult,
    signals: SignalsResult,
    state: _AnnotationState,
    width: int,
    height: int,
) -> None:
    if frame_idx >= extraction.n_frames:
        return

    kp_frame = extraction.keypoints[frame_idx]
    if extraction.detected[frame_idx]:
        _draw_skeleton(frame, kp_frame, width, height)
        _draw_hip_offset(frame, kp_frame, width, height)

    hip_x, hip_y = signals.hip_center[frame_idx]
    if np.isnan(hip_x) or np.isnan(hip_y):
        # Gap too long (or touching a clip edge) to interpolate -- see
        # fill_short_gaps in util.py, used by signals.py. Break the trail
        # here instead of drawing a straight line across frames where we
        # genuinely don't know where the hips were.
        state.hip_history.clear()
    else:
        hip_px = _to_px(hip_x, hip_y, width, height)
        state.hip_history.append(hip_px)
        if len(state.hip_history) > state.trail_len:
            state.hip_history.pop(0)
        _draw_com_trail(frame, state.hip_history)

    on_wall = bool(signals.on_wall[frame_idx])
    is_stalled = frame_idx in state.stall_frames
    attempt_idx = state.attempt_for_frame.get(frame_idx)
    _draw_status(frame, on_wall, is_stalled, attempt_idx)

    fall = state.fall_for_frame.get(frame_idx)
    if fall is not None:
        _draw_fall_banner(frame, fall)


def _dim_frame(frame: np.ndarray, factor: float) -> np.ndarray:
    """A darkened copy of frame (never mutates it, never exceeds its values)."""
    return (frame.astype(np.float32) * factor).astype(np.uint8)


def _render_video(
    video_path: Path,
    output_path: Path,
    output_size: tuple[int, int],
    fps: float,
    process_frame: Callable[[np.ndarray, int], np.ndarray],
) -> None:
    """Shared read/process/write loop for both render_overlay and render_ghost_view."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, output_size)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        writer.write(process_frame(frame, frame_idx))
        frame_idx += 1

    cap.release()
    writer.release()


def render_overlay(
    video_path: Path,
    extraction: ExtractionResult,
    signals: SignalsResult,
    output_path: Path,
) -> None:
    width, height, fps = extraction.width, extraction.height, extraction.fps
    state = _AnnotationState(signals, fps)

    def process_frame(frame: np.ndarray, frame_idx: int) -> np.ndarray:
        _annotate_frame(frame, frame_idx, extraction, signals, state, width, height)
        return frame

    _render_video(video_path, output_path, (width, height), fps, process_frame)


def render_ghost_view(
    video_path: Path,
    extraction: ExtractionResult,
    signals: SignalsResult,
    output_path: Path,
) -> None:
    """Side-by-side: original footage next to skeleton-only, faintly under it.

    Both variants from the project doc in one render: the left half is the
    untouched original ("next to"), the right half is the annotations drawn
    over a dimmed copy of the same frame rather than solid black ("faintly
    under"), so the pose is still legible against real footage without the
    visual clutter of the full-brightness original behind it.
    """
    width, height, fps = extraction.width, extraction.height, extraction.fps
    state = _AnnotationState(signals, fps)

    def process_frame(frame: np.ndarray, frame_idx: int) -> np.ndarray:
        ghost = _dim_frame(frame, GHOST_DIM_FACTOR)
        _annotate_frame(ghost, frame_idx, extraction, signals, state, width, height)
        return np.hstack([frame, ghost])

    _render_video(video_path, output_path, (width * 2, height), fps, process_frame)
