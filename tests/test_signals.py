import numpy as np
import pytest

from climb_pose_analyzer.extract import ExtractionResult
from climb_pose_analyzer.landmarks import LEFT_HIP, LEFT_SHOULDER, NUM_LANDMARKS, RIGHT_HIP, RIGHT_SHOULDER
from climb_pose_analyzer.signals import _detect_drops, compute_signals

FPS = 30.0
TORSO_SCALE = 0.1


def _on_wall_until(transition: int, n: int) -> np.ndarray:
    return np.arange(n) < transition


def _drops(on_wall, vy, hip_y):
    return _detect_drops(on_wall, vy, hip_y, TORSO_SCALE, FPS, drop_speed_fraction=4.0, drop_window_seconds=1.0)


class TestDetectDrops:
    def test_fast_descent_is_measured(self):
        vy = np.zeros(60)
        vy[31] = 6.0 * TORSO_SCALE
        drops = _drops(_on_wall_until(30, 60), vy, np.linspace(0.3, 0.9, 60))
        assert [(d.transition_frame, d.confidence) for d in drops] == [(30, "measured")]
        assert drops[0].peak_drop_speed == pytest.approx(6.0)

    def test_slow_descent_is_not_a_drop(self):
        assert _drops(_on_wall_until(30, 60), np.full(60, TORSO_SCALE), np.linspace(0.3, 0.9, 60)) == []

    def test_fast_movement_outside_the_window_is_ignored(self):
        vy = np.zeros(200)
        vy[[69, 130]] = 6.0 * TORSO_SCALE
        assert _drops(_on_wall_until(100, 200), vy, np.linspace(0.3, 0.9, 200)) == []

    def test_climber_vanishing_on_the_wall_is_tracking_lost(self):
        hip_y = np.full(60, 0.4)
        hip_y[30:] = np.nan
        drops = _drops(_on_wall_until(30, 60), np.where(np.isnan(hip_y), np.nan, 0.0), hip_y)
        assert [(d.confidence, d.peak_drop_speed) for d in drops] == [("tracking_lost", None)]

    def test_tracking_loss_after_a_slow_descent_is_not_a_drop(self):
        hip_y = np.linspace(0.3, 0.9, 60)
        hip_y[40:50] = np.nan
        assert _drops(_on_wall_until(30, 60), np.zeros(60), hip_y) == []

    def test_measured_speed_wins_over_tracking_lost(self):
        vy = np.zeros(60)
        vy[29] = 6.0 * TORSO_SCALE
        hip_y = np.full(60, 0.4)
        hip_y[30:] = np.nan
        assert [d.confidence for d in _drops(_on_wall_until(30, 60), vy, hip_y)] == ["measured"]

    def test_clip_ending_on_the_wall_has_no_drop(self):
        assert _drops(np.ones(30, dtype=bool), np.full(30, 10.0 * TORSO_SCALE), np.full(30, 0.4)) == []


def _climb(lost_seconds: float, hip_y_after: float = 0.4) -> ExtractionResult:
    """2 s on the ground, 2 s climbing from 0.6 to 0.5, a tracking loss, 2 s at hip_y_after, 2 s on the ground."""
    s = int(FPS)
    lost = int(lost_seconds * FPS)
    hip_y = np.concatenate(
        [
            np.full(2 * s, 0.8),
            np.linspace(0.6, 0.5, 2 * s),
            np.full(lost, np.nan),
            np.full(2 * s, hip_y_after),
            np.full(2 * s, 0.8),
        ]
    )
    kp = np.full((len(hip_y), NUM_LANDMARKS, 4), 0.5)
    kp[:, [LEFT_HIP, RIGHT_HIP], 1] = hip_y[:, None]
    kp[:, [LEFT_SHOULDER, RIGHT_SHOULDER], 1] = hip_y[:, None] - TORSO_SCALE
    detected = ~np.isnan(hip_y)
    kp[~detected] = np.nan
    return ExtractionResult(fps=FPS, width=720, height=1280, keypoints=kp, detected=detected)


class TestAttemptsAcrossTrackingLoss:
    def test_loss_between_on_wall_positions_is_one_attempt(self):
        signals = compute_signals(_climb(lost_seconds=2))
        assert len(signals.attempts) == 1
        assert [d.transition_time for d in signals.drops] == [pytest.approx(8.0, abs=0.2)]

    def test_straight_climb_stays_efficient_across_the_loss(self):
        attempt = compute_signals(_climb(lost_seconds=2)).attempts[0]
        assert attempt.movement_efficiency == pytest.approx(1.0)

    def test_long_loss_splits_the_attempt(self):
        signals = compute_signals(_climb(lost_seconds=4, hip_y_after=0.52))
        assert len(signals.attempts) == 2
        assert [d.confidence for d in signals.drops] == ["measured"]

    def test_loss_ending_on_the_ground_ends_the_attempt(self):
        signals = compute_signals(_climb(lost_seconds=2, hip_y_after=0.8))
        assert len(signals.attempts) == 1
        assert signals.attempts[0].end_time == pytest.approx(4.0, abs=0.2)
        assert [d.confidence for d in signals.drops] == ["tracking_lost"]
