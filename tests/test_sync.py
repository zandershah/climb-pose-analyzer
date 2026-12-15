import numpy as np
import pytest

from climb_pose_analyzer.replay.sync import in_order, timeline


def test_the_faster_attempt_waits_at_each_pinned_moment():
    # a reaches the hold 2 s in, b 5 s in; both then take 1 s to the next one.
    tl = timeline([(2.0, 5.0), (3.0, 6.0)], 10.0, 8.0)
    assert tl.first(tl.b, 5.0) == pytest.approx(tl.first(tl.a, 2.0), abs=0.06)
    assert tl.first(tl.b, 6.0) == pytest.approx(tl.first(tl.a, 3.0), abs=0.06)
    # During the lead-in a holds its first frame until it has 2 s left to the pin.
    assert tl.a[0] == 0.0 and tl.b[0] == 0.0
    assert tl.a[np.searchsorted(tl.times, 2.5)] == pytest.approx(0.0)


def test_both_clips_run_to_their_ends_and_never_go_back():
    tl = timeline([(4.0, 1.0), (6.0, 5.0)], 9.0, 12.0)
    assert tl.a[-1] == pytest.approx(9.0) and tl.b[-1] == pytest.approx(12.0)
    assert (np.diff(tl.a) >= -1e-9).all() and (np.diff(tl.b) >= -1e-9).all()
    # Between the pins b needs 4 s and a 2 s, so a waits 2 s at 6.0.
    assert ((tl.a == 6.0) & (tl.b < 5.0)).sum() == pytest.approx(2.0 / 0.05, abs=2)


def test_no_pins_starts_both_together():
    tl = timeline([], 3.0, 2.0)
    assert tl.length == pytest.approx(3.0)
    assert tl.b[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(tl.a, tl.times, atol=1e-9)


def test_pins_out_of_order_are_dropped():
    assert in_order([(1.0, 1.0), (2.0, 0.5), (3.0, 2.0)]) == [(1.0, 1.0), (3.0, 2.0)]


def test_a_trimmed_clip_shows_from_its_trim():
    tl = timeline([(12.0, 3.0)], 20.0, 8.0, a_from=10.0)
    assert tl.a.min() == pytest.approx(10.0)
    assert tl.first(tl.a, 12.0) == pytest.approx(tl.first(tl.b, 3.0), abs=0.06)
