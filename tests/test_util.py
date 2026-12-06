import numpy as np

from climb_pose_analyzer.util import clean_runs, fill_short_gaps, scan_true_runs, smooth


class TestFillShortGaps:
    def test_mid_array_short_gap_interpolates(self):
        values = np.array([1.0, 2.0, np.nan, np.nan, 5.0])
        out = fill_short_gaps(values, max_gap=2)
        assert np.allclose(out, [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_gap_longer_than_max_stays_nan(self):
        values = np.array([1.0, np.nan, np.nan, np.nan, 5.0])
        out = fill_short_gaps(values, max_gap=2)
        assert np.isnan(out[1:4]).all()
        assert out[0] == 1.0
        assert out[4] == 5.0

    def test_gap_touching_start_stays_nan(self):
        # no real value before the gap to interpolate from
        values = np.array([np.nan, np.nan, 3.0, 4.0])
        out = fill_short_gaps(values, max_gap=5)
        assert np.isnan(out[0:2]).all()

    def test_gap_touching_end_stays_nan(self):
        values = np.array([1.0, 2.0, np.nan, np.nan])
        out = fill_short_gaps(values, max_gap=5)
        assert np.isnan(out[2:4]).all()

    def test_no_gaps_unchanged(self):
        values = np.array([1.0, 2.0, 3.0])
        out = fill_short_gaps(values, max_gap=2)
        assert np.allclose(out, values)


class TestScanTrueRuns:
    def test_basic_runs(self):
        mask = np.array([False, True, True, False, True, False])
        assert scan_true_runs(mask) == [(1, 3), (4, 5)]

    def test_no_runs(self):
        assert scan_true_runs(np.array([False, False, False])) == []

    def test_all_true(self):
        assert scan_true_runs(np.array([True, True])) == [(0, 2)]

    def test_offset_shifts_indices(self):
        mask = np.array([True, True, False, True])
        assert scan_true_runs(mask, offset=100) == [(100, 102), (103, 104)]

    def test_offset_recovers_absolute_position_from_a_slice(self):
        # Mirrors the actual call pattern in signals.py's stall-detection loop:
        # a boolean condition evaluated on a slice of a larger per-video array
        # (e.g. `speed[i:j] < threshold`), scanned with offset=i so the
        # returned frame numbers are absolute (video-wide), not slice-relative.
        full_length = 20
        attempt_start, attempt_end = 5, 15  # the attempt's span within the full video
        stall_start, stall_end = 8, 12  # the stall's true absolute position

        full_mask = np.zeros(full_length, dtype=bool)
        full_mask[stall_start:stall_end] = True

        attempt_slice = full_mask[attempt_start:attempt_end]
        recovered = scan_true_runs(attempt_slice, offset=attempt_start)

        assert recovered == [(stall_start, stall_end)]


class TestCleanRuns:
    def test_bridges_short_gap_between_true_runs(self):
        # True run, 1-frame False gap, True run -- bridge_false_run=1 should join them
        mask = np.array([True, True, False, True, True])
        out = clean_runs(mask, min_true_run=1, bridge_false_run=1)
        assert out.all()

    def test_does_not_bridge_gap_longer_than_threshold(self):
        mask = np.array([True, True, False, False, True, True])
        out = clean_runs(mask, min_true_run=1, bridge_false_run=1)
        assert scan_true_runs(out) == [(0, 2), (4, 6)]

    def test_drops_run_shorter_than_min(self):
        mask = np.array([False, True, True, False, False, False])
        out = clean_runs(mask, min_true_run=3, bridge_false_run=0)
        assert not out.any()

    def test_keeps_run_at_exactly_min_length(self):
        mask = np.array([True, True, True, False])
        out = clean_runs(mask, min_true_run=3, bridge_false_run=0)
        assert scan_true_runs(out) == [(0, 3)]

    def test_does_not_bridge_gap_touching_array_edge(self):
        # False run touches index 0 -- no True data outside the array to bridge from
        mask = np.array([False, True, True])
        out = clean_runs(mask, min_true_run=1, bridge_false_run=5)
        assert scan_true_runs(out) == [(1, 3)]


class TestSmooth:
    def test_window_one_is_identity(self):
        values = np.array([1.0, 5.0, 2.0])
        assert np.allclose(smooth(values, window=1), values)

    def test_constant_signal_unchanged(self):
        values = np.full(10, 3.0)
        assert np.allclose(smooth(values, window=4), values)

    def test_output_same_length_as_input(self):
        values = np.arange(7, dtype=float)
        assert len(smooth(values, window=3)) == len(values)
