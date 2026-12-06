"""Run MediaPipe PoseLandmarker over a video and collect per-frame keypoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .landmarks import NUM_LANDMARKS

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "pose_landmarker_lite.task"


@dataclass
class ExtractionResult:
    fps: float
    width: int
    height: int
    # (n_frames, 33, 4): x_norm, y_norm, z, visibility. NaN where no pose detected.
    keypoints: np.ndarray
    detected: np.ndarray  # (n_frames,) bool

    @property
    def n_frames(self) -> int:
        return self.keypoints.shape[0]

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            fps=self.fps,
            width=self.width,
            height=self.height,
            keypoints=self.keypoints,
            detected=self.detected,
        )

    @classmethod
    def load(cls, path: Path) -> "ExtractionResult":
        data = np.load(path)
        return cls(
            fps=float(data["fps"]),
            width=int(data["width"]),
            height=int(data["height"]),
            keypoints=data["keypoints"],
            detected=data["detected"],
        )


def extract_keypoints(video_path: Path, model_path: Path = DEFAULT_MODEL_PATH) -> ExtractionResult:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    base_options = BaseOptions(model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        output_segmentation_masks=False,
    )

    keypoints_list: list[np.ndarray] = []
    detected_list: list[bool] = []

    last_timestamp_ms = -1
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            timestamp_ms = int(round(frame_idx * 1000.0 / fps))
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                frame_kp = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)
                keypoints_list.append(frame_kp)
                detected_list.append(True)
            else:
                keypoints_list.append(np.full((NUM_LANDMARKS, 4), np.nan, dtype=np.float32))
                detected_list.append(False)

            frame_idx += 1

    cap.release()

    keypoints = np.stack(keypoints_list, axis=0)
    detected = np.array(detected_list, dtype=bool)

    return ExtractionResult(fps=fps, width=width, height=height, keypoints=keypoints, detected=detected)
