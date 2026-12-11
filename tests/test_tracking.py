import numpy as np

from climb_pose_analyzer.extract import ExtractionResult
from climb_pose_analyzer.landmarks import LEFT_HIP, LEFT_SHOULDER, NUM_LANDMARKS, RIGHT_HIP, RIGHT_SHOULDER
from climb_pose_analyzer.tracking import reject_false_detections

TORSO = 0.1


def _extraction(hip_y: list[float]) -> ExtractionResult:
    y = np.array(hip_y)
    kp = np.full((len(y), NUM_LANDMARKS, 4), 0.5)
    kp[:, [LEFT_HIP, RIGHT_HIP], 1] = y[:, None]
    kp[:, [LEFT_SHOULDER, RIGHT_SHOULDER], 1] = y[:, None] - TORSO
    detected = ~np.isnan(y)
    kp[~detected] = np.nan
    return ExtractionResult(fps=30.0, width=100, height=100, keypoints=kp, detected=detected)


LOST = [np.nan] * 5


def test_short_run_above_the_climber_is_rejected():
    extraction = _extraction([0.5] * 30 + LOST + [0.3] * 5 + LOST + [0.5] * 30)
    result = reject_false_detections(extraction)
    assert not result.detected[35:40].any()
    assert np.isnan(result.keypoints[35:40]).all()
    assert result.detected.sum() == 60


def test_short_runs_continuing_a_drop_are_kept():
    extraction = _extraction([0.5] * 30 + LOST + [0.6] * 4 + LOST + [0.8] * 4)
    assert reject_false_detections(extraction).detected.sum() == 38


def test_short_run_too_far_below_is_rejected():
    extraction = _extraction([0.2] * 30 + [np.nan] + [0.9] * 4)
    assert reject_false_detections(extraction).detected.sum() == 30


def test_long_run_is_kept_wherever_it_is():
    extraction = _extraction([0.5] * 30 + LOST + [0.2] * 15)
    assert reject_false_detections(extraction).detected.sum() == 45


def test_input_is_not_modified():
    extraction = _extraction([0.5] * 30 + LOST + [0.3] * 5)
    reject_false_detections(extraction)
    assert extraction.detected.sum() == 35
    assert not np.isnan(extraction.keypoints[35:]).any()


def test_no_detections():
    assert not reject_false_detections(_extraction([np.nan] * 10)).detected.any()


def test_flicker_during_an_ascent_is_kept():
    hip_y = np.linspace(0.8, 0.3, 240)
    hip_y[11::12] = np.nan
    assert reject_false_detections(_extraction(list(hip_y))).detected.sum() == 220


def test_flickering_false_detection_is_rejected():
    extraction = _extraction([0.5] * 30 + LOST + [0.3, 0.3, np.nan, 0.3, 0.3] + LOST + [0.5] * 30)
    assert reject_false_detections(extraction).detected.sum() == 60


def test_losses_longer_than_the_flicker_limit_during_an_ascent_are_kept():
    hip_y = np.linspace(0.8, 0.5, 240)
    hip_y[(np.arange(240) >= 30) & (np.arange(240) % 24 >= 12)] = np.nan
    extraction = _extraction(list(hip_y))
    assert reject_false_detections(extraction).detected.sum() == extraction.detected.sum()


def test_scattered_false_frames_do_not_add_up_to_a_long_run():
    scattered = ([0.2] + [np.nan] * 9) * 3
    extraction = _extraction([0.5] * 30 + LOST + scattered + [0.5] * 30)
    assert reject_false_detections(extraction).detected.sum() == 60
