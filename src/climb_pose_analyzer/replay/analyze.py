"""One streaming pass over a clip: poses of up to three people, and the clip's place on the wall."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import wall
from .video import frames, frames_between

MAX_PEOPLE = 3
WALL_STEP = 3


@dataclass
class ClipAnalysis:
    times: np.ndarray  # (n_frames,) seconds, from the video's own clock
    size: tuple[int, int]  # width, height of the analysed frames
    people: np.ndarray  # (n_frames, MAX_PEOPLE, 33, 3): x, y in pixels, visibility; NaN where nobody
    to_wall: np.ndarray  # (n_frames, 3, 3), NaN where the frame could not be placed
    first_frame: int = 0  # the clip's own index of the first analysed frame, when it was trimmed

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path, times=self.times, size=np.array(self.size), people=self.people, to_wall=self.to_wall, first_frame=self.first_frame
        )

    @classmethod
    def load(cls, path: Path) -> ClipAnalysis:
        d = np.load(path)
        first = int(d["first_frame"]) if "first_frame" in d.files else 0
        return cls(d["times"], tuple(int(v) for v in d["size"]), d["people"], d["to_wall"], first)

    @property
    def fps(self) -> float:
        return float(1.0 / np.median(np.diff(self.times))) if len(self.times) > 1 else 30.0

    def frame_at(self, t: float) -> int:
        return int(min(np.searchsorted(self.times, t), len(self.times) - 1))

    @property
    def placed_fraction(self) -> float:
        return float(np.isfinite(self.to_wall[:, 0, 0]).mean())


@dataclass
class WallPicture:
    image: np.ndarray
    features: wall.Features

    def save(self, path: Path) -> None:
        cv2.imwrite(str(path.with_suffix(".jpg")), self.image)
        np.savez_compressed(path.with_suffix(".npz"), points=self.features.points, descriptors=self.features.descriptors)

    @classmethod
    def load(cls, path: Path) -> WallPicture:
        d = np.load(path.with_suffix(".npz"))
        return cls(cv2.imread(str(path.with_suffix(".jpg"))), wall.Features(d["points"], d["descriptors"]))


def _landmarker(model: Path):
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=MAX_PEOPLE,
    )
    return vision.PoseLandmarker.create_from_options(options)


def wall_picture_from(path: Path, time_s: float, model: Path) -> WallPicture:
    """The wall picture is one frame of a clip, with the people in it masked out of its features."""
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
    import mediapipe as mp

    for t, f in frames(path):
        if t >= time_s:
            break
    else:
        raise ValueError(f"{path} is shorter than {time_s} s")
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)), num_poses=MAX_PEOPLE)
    with vision.PoseLandmarker.create_from_options(options) as lm:
        result = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    h, w = f.shape[:2]
    people = [np.array([[p.x * w, p.y * h, 1.0] for p in pose]) for pose in result.pose_landmarks]
    return WallPicture(f, wall.features(f, people))


def analyze_clip(path: Path, picture: WallPicture, model: Path, start: float = 0.0, end: float | None = None) -> ClipAnalysis:
    """Analyses the clip from start to end seconds; times stay those of the whole clip."""
    import mediapipe as mp

    times, people_per_frame = [], []
    direct, inliers, to_previous = [], [], []
    previous = None
    size = None
    first = None
    with _landmarker(model) as lm:
        for i, (index, t, f) in enumerate(frames_between(path, start, end)):
            if first is None:
                first = index
            h, w = f.shape[:2]
            size = (w, h)
            ms = int(round(t * 1000))
            if times and ms <= int(round(times[-1] * 1000)):
                ms = int(round(times[-1] * 1000)) + 1
            result = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), ms)
            times.append(t)
            people = [np.array([[p.x * w, p.y * h, p.visibility] for p in pose]) for pose in result.pose_landmarks]
            k = np.full((MAX_PEOPLE, 33, 3), np.nan)
            for j, q in enumerate(people[:MAX_PEOPLE]):
                k[j] = q
            people_per_frame.append(k)
            if i % WALL_STEP == 0:
                feats = wall.features(f, people)
                hm, n = wall.homography(feats, picture.features)
                direct.append(hm)
                inliers.append(n)
                to_previous.append(wall.homography(feats, previous)[0] if previous is not None else None)
                previous = feats
    if size is None:
        raise RuntimeError(f"video has no frames between {start} and {end} s: {path}")
    n_frames = len(people_per_frame)
    to_wall = wall.per_frame(wall.chain(direct, inliers, to_previous, size), WALL_STEP, n_frames, size)
    return ClipAnalysis(np.array(times), size, np.array(people_per_frame), to_wall, first)
