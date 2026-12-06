import numpy as np
import pytest

from climb_pose_analyzer.signals import _detect_falls

FPS = 30.0
TORSO_SCALE = 0.1


def _on_wall_with_one_transition(n: int, transition: int) -> np.ndarray:
    on_wall = np.zeros(n, dtype=bool)
    on_wall[:transition] = True
    return on_wall


class TestDetectFalls:
    def test_measured_spike_above_threshold_is_a_fall(self):
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.zeros(n)
        vy[31] = 6.0 * TORSO_SCALE  # above the fall_speed_fraction=4.0 default
        hip_y_s = np.linspace(0.3, 0.9, n)  # no NaNs anywhere

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].transition_frame == 30
        assert falls[0].confidence == "measured"
        assert falls[0].peak_drop_speed == pytest.approx(6.0)

    def test_speed_below_threshold_and_fully_tracked_is_not_a_fall(self):
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 1.0 * TORSO_SCALE)  # below threshold everywhere
        hip_y_s = np.linspace(0.3, 0.9, n)  # no NaNs anywhere

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_tracking_lost_at_transition_flagged_when_speed_unmeasurable(self):
        # Mirrors the real clip2 case: no measurable spike (tracking dropped
        # out right as the climber left the wall), but the dropout itself is
        # evidence worth flagging rather than silently reporting "no fall".
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.linspace(0.3, 0.9, n)
        hip_y_s[29:35] = np.nan  # gap straddling the transition

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].confidence == "tracking_lost"
        assert falls[0].peak_drop_speed is None

    def test_nan_gap_far_from_transition_does_not_trigger_tracking_lost(self):
        # transition at 100, +-1s (30-frame) window covers [70, 130) -- a gap
        # at the very start of a longer clip is well outside that window.
        n = 200
        on_wall = _on_wall_with_one_transition(n, transition=100)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.linspace(0.3, 0.9, n)
        hip_y_s[0:5] = np.nan

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_measured_spike_preferred_over_tracking_lost_when_both_present(self):
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.zeros(n)
        vy[32] = 6.0 * TORSO_SCALE
        hip_y_s = np.linspace(0.3, 0.9, n)
        hip_y_s[29:31] = np.nan  # a short gap also overlaps the window

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].confidence == "measured"

    def test_no_transitions_means_no_falls(self):
        n = 30
        on_wall = np.ones(n, dtype=bool)  # never goes off wall
        vy = np.full(n, 10.0 * TORSO_SCALE)
        hip_y_s = np.linspace(0.3, 0.9, n)

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_tracking_lost_suppressed_when_net_position_moves_up_across_gap(self):
        # Mirrors a real false positive: a big dynamic move lost tracking
        # (same as a fall would), but the climber ended up higher on the
        # wall afterward, not lower -- not a fall.
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.full(n, 0.5)
        hip_y_s[25] = 0.54  # last valid sample before the gap
        hip_y_s[26:35] = np.nan
        hip_y_s[35] = 0.33  # first valid sample after the gap: higher on the wall

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_tracking_lost_kept_when_net_position_moves_down_across_gap(self):
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.full(n, 0.5)
        hip_y_s[25] = 0.4  # last valid sample before the gap
        hip_y_s[26:35] = np.nan
        hip_y_s[35] = 0.8  # first valid sample after the gap: lower (toward the floor)

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].confidence == "tracking_lost"

    def test_tracking_lost_kept_when_gap_runs_off_the_end_of_the_clip(self):
        # No "after" sample exists at all, so direction can't be confirmed
        # either way -- stay flagged rather than assume it's safe to drop.
        n = 40
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.full(n, 0.5)
        hip_y_s[25] = 0.4
        hip_y_s[26:] = np.nan  # gap runs to the end of the array

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].confidence == "tracking_lost"

    def test_unrelated_dropout_elsewhere_in_window_does_not_corrupt_direction_check(self):
        # Regression test for a review finding: an earlier, unrelated tracking
        # flicker and the real transition-adjacent dropout both fall inside
        # the +-1s window. The direction check must anchor at the transition
        # frame itself (walking outward to the nearest real sample on each
        # side) rather than merging every NaN run in the window into one
        # envelope -- merging compared a stale pre-flicker reading against
        # the post-transition reading and flipped the verdict in the
        # original implementation.
        n = 100
        on_wall = _on_wall_with_one_transition(n, transition=60)
        vy = np.full(n, 0.5 * TORSO_SCALE)  # below threshold everywhere
        hip_y_s = np.full(n, 0.5)
        hip_y_s[38] = 0.50  # last valid sample before the unrelated flicker
        hip_y_s[39:42] = np.nan  # unrelated flicker, well before the transition
        hip_y_s[42:59] = 0.10  # real tracked data: climber near the top
        hip_y_s[59:63] = np.nan  # the actual transition-adjacent dropout
        hip_y_s[63:] = 0.12  # real data just after: a small genuine drop

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].confidence == "tracking_lost"

    def test_direction_check_exact_equality_suppresses(self):
        # Pins down current behavior at the no-margin boundary flagged by
        # review: the suppression condition is `after <= before`, so an
        # exact match (no measurable net change) suppresses. Only one real
        # clip backs this threshold (a clear 0.542 -> 0.327 case); this is a
        # documented decision, not a claim that the boundary is exactly
        # right -- revisit if more real clips show noise near this edge.
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.full(n, 0.5)
        hip_y_s[25] = 0.4
        hip_y_s[26:35] = np.nan
        hip_y_s[35] = 0.4  # identical to the before-sample: zero net change

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_direction_check_has_no_noise_margin(self):
        # A hair's-width net downward reading (within plausible tracking
        # noise, not a real fall) still keeps the flag -- there's no
        # tolerance band around zero. Documented per review as an accepted,
        # undertested threshold rather than a bug.
        n = 60
        on_wall = _on_wall_with_one_transition(n, transition=30)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.full(n, 0.5)
        hip_y_s[25] = 0.500
        hip_y_s[26:35] = np.nan
        hip_y_s[35] = 0.501  # a hair lower than before -- plausibly just noise

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].confidence == "tracking_lost"

    def test_nan_run_starting_exactly_at_window_end_is_excluded(self):
        # The overlap check is `i < hi and j > lo` (half-open interval) --
        # pins down that a run starting exactly at `hi` doesn't count as
        # touching the window, which review asked for directly rather than
        # inferring from code reading alone.
        n = 100
        on_wall = _on_wall_with_one_transition(n, transition=50)  # window = [20, 80)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.linspace(0.3, 0.9, n)
        hip_y_s[80:85] = np.nan  # starts exactly at hi

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_nan_run_ending_exactly_at_window_start_is_excluded(self):
        n = 100
        on_wall = _on_wall_with_one_transition(n, transition=50)  # window = [20, 80)
        vy = np.full(n, 0.5 * TORSO_SCALE)
        hip_y_s = np.linspace(0.3, 0.9, n)
        hip_y_s[15:20] = np.nan  # ends exactly at lo

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert falls == []

    def test_multiple_transitions_each_evaluated_independently(self):
        n = 90
        on_wall = np.zeros(n, dtype=bool)
        on_wall[0:20] = True  # transition at 20: a real fall
        on_wall[40:60] = True  # transition at 60: a clean departure, no fall
        vy = np.zeros(n)
        vy[21] = 6.0 * TORSO_SCALE
        hip_y_s = np.linspace(0.3, 0.9, n)

        falls = _detect_falls(on_wall, vy, hip_y_s, TORSO_SCALE, FPS, fall_speed_fraction=4.0, fall_window_seconds=1.0)

        assert len(falls) == 1
        assert falls[0].transition_frame == 20
