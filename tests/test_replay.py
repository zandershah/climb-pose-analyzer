import numpy as np
import pytest

from climb_pose_analyzer.landmarks import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from climb_pose_analyzer.replay import wall
from climb_pose_analyzer.replay.analyze import ClipAnalysis
from climb_pose_analyzer.replay.climber import Climber, Rest, attempt_end, attempt_rests, drops, follow, rests
from climb_pose_analyzer.replay.compare import compare, find_split, shared_sequence

FPS = 30.0
SIZE = (720, 1280)
TORSO = 50.0


def shift(dx: float, dy: float = 0.0) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


def body(hip_x: float, hip_y: float) -> np.ndarray:
    k = np.zeros((33, 3))
    k[:, 0], k[:, 1], k[:, 2] = hip_x, hip_y, 0.9
    k[[LEFT_SHOULDER, RIGHT_SHOULDER], 1] = hip_y - TORSO
    return k


def clip_of(tracks: list[np.ndarray]) -> ClipAnalysis:
    """tracks: (n, 2) hip positions per person, NaN where that person is not detected."""
    n = len(tracks[0])
    people = np.full((n, 3, 33, 3), np.nan)
    for j, t in enumerate(tracks):
        for i in range(n):
            if np.isfinite(t[i, 0]):
                people[i, j] = body(*t[i])
    return ClipAnalysis(np.arange(n) / FPS, (720, 1280), people, np.tile(np.eye(3), (n, 1, 1)))


def climber_of(hips: np.ndarray, limbs: dict[int, np.ndarray] | None = None) -> Climber:
    n = len(hips)
    xy = np.repeat(hips[:, None, :], 33, axis=1).astype(float)
    xy[:, [LEFT_SHOULDER, RIGHT_SHOULDER], 1] -= TORSO
    for idx, track in (limbs or {}).items():
        xy[:, idx] = track
    xy[np.isnan(hips[:, 0])] = np.nan
    return Climber(np.arange(n) / FPS, xy, np.full((n, 33), 0.9), TORSO, np.zeros(n, int))


class TestChain:
    def test_weak_match_is_filled_from_the_nearer_good_side(self):
        direct = [shift(0), None, None, None, shift(30)]
        inliers = [100, 0, 0, 0, 100]
        to_previous = [None, shift(5), shift(5), shift(5), shift(5)]
        out = wall.chain(direct, inliers, to_previous, SIZE)
        assert out[1][0, 2] == pytest.approx(5)
        assert out[2][0, 2] == pytest.approx(10)
        assert out[3][0, 2] == pytest.approx(25)

    def test_unplaceable_samples_stay_empty(self):
        out = wall.chain([None, None], [0, 0], [None, None], SIZE)
        assert out == [None, None]

    def test_weak_match_that_agrees_replaces_the_estimate(self):
        out = wall.chain([shift(0), shift(7)], [100, 30], [None, shift(5)], SIZE)
        assert out[1][0, 2] == pytest.approx(7)

    def test_weak_match_that_disagrees_is_ignored(self):
        out = wall.chain([shift(0), shift(300)], [100, 30], [None, shift(5)], SIZE)
        assert out[1][0, 2] == pytest.approx(5)

    def test_best_weak_match_starts_the_chain_when_none_is_strong(self):
        out = wall.chain([shift(0), shift(10), None], [30, 40, 0], [None, shift(10), shift(4)], SIZE)
        assert out[1][0, 2] == pytest.approx(10)
        assert out[0][0, 2] == pytest.approx(0)
        assert out[2][0, 2] == pytest.approx(14)

    def test_frames_between_samples_are_interpolated(self):
        h = wall.per_frame([shift(0), shift(30)], 3, 4, (720, 1280))
        assert h[1][0, 2] == pytest.approx(10)
        assert h[3][0, 2] == pytest.approx(30)

    def test_unplaced_sample_leaves_frames_unplaced(self):
        h = wall.per_frame([shift(0), None, None], 3, 9, (720, 1280))
        assert np.isfinite(h[:3, 0, 0]).all() and np.isnan(h[6, 0, 0])


class TestFollow:
    def test_follows_the_tapped_person_through_a_gap(self):
        n = 90
        climber = np.column_stack([np.linspace(300, 400, n), np.full(n, 600.0)])
        climber[40:50] = np.nan
        other = np.column_stack([np.full(n, 600.0), np.full(n, 900.0)])
        c = follow(clip_of([other, climber]), 1.0, (333, 600))
        assert set(c.pick[c.pick >= 0]) == {1}
        assert np.isnan(c.wall_xy[45, 0, 0])
        assert c.wall_xy[80, LEFT_HIP, 0] == pytest.approx(climber[80, 0])

    def test_does_not_jump_to_someone_far_away(self):
        n = 60
        climber = np.column_stack([np.full(n, 300.0), np.full(n, 600.0)])
        climber[30:] = np.nan
        passerby = np.full((n, 2), np.nan)
        passerby[31:] = [650, 1000]
        c = follow(clip_of([climber, passerby]), 0.5, (300, 600))
        assert (c.pick[31:40] == -1).all()

    def test_tap_far_from_everyone_is_refused(self):
        n = 30
        bystander = np.column_stack([np.full(n, 600.0), np.full(n, 900.0)])
        with pytest.raises(ValueError, match="near the tapped point"):
            follow(clip_of([bystander]), 0.5, (100, 100))

    def test_tap_on_a_missed_frame_uses_a_nearby_one(self):
        n = 60
        climber = np.column_stack([np.full(n, 300.0), np.full(n, 600.0)])
        climber[14:17] = np.nan
        bystander = np.column_stack([np.full(n, 1000.0), np.full(n, 600.0)])
        c = follow(clip_of([bystander, climber]), 15 / FPS, (300, 600))
        assert set(c.pick[c.pick >= 0]) == {1}

    def test_tap_on_an_unplaced_frame(self):
        clip = clip_of([np.column_stack([np.full(10, 300.0), np.full(10, 600.0)])])
        clip.to_wall[5] = np.nan
        with pytest.raises(ValueError, match="could not be placed"):
            follow(clip, 5 / FPS, (300, 600))

    def test_nobody_at_the_seed(self):
        with pytest.raises(ValueError):
            follow(clip_of([np.full((10, 2), np.nan)]), 0.1, (0, 0))


class TestDrops:
    def test_fast_fall_from_the_top(self):
        hy = np.concatenate([np.linspace(800, 400, 120), np.full(30, 400.0), np.linspace(400, 900, 12), np.full(30, 900.0)])
        hips = np.column_stack([np.full(len(hy), 300.0), hy])
        assert drops(climber_of(hips)) == [pytest.approx(150 / FPS, abs=0.3)]

    def test_fall_while_hidden_is_found(self):
        hy = np.concatenate([np.full(60, 400.0), np.full(15, np.nan), np.full(30, 900.0)])
        hips = np.column_stack([np.where(np.isnan(hy), np.nan, 300.0), hy])
        assert len(drops(climber_of(hips))) == 1

    def test_sideways_jump_is_not_a_drop(self):
        hy = np.concatenate([np.full(60, 400.0), np.full(30, 900.0)])
        hx = np.concatenate([np.full(60, 300.0), np.full(30, 700.0)])
        assert drops(climber_of(np.column_stack([hx, hy]))) == []

    def test_slow_climb_down_is_not_a_drop(self):
        hy = np.concatenate([np.full(30, 400.0), np.linspace(400, 900, 150)])
        assert drops(climber_of(np.column_stack([np.full(180, 300.0), hy]))) == []


    def test_fall_that_does_not_reach_the_mat_is_not_a_drop(self):
        hy = np.concatenate([np.full(30, 900.0), np.full(60, 400.0), np.full(30, 600.0)])
        assert drops(climber_of(np.column_stack([np.full(120, 300.0), hy]))) == []

    def test_fall_right_after_tracking_starts_is_not_a_drop(self):
        hy = np.concatenate([np.full(30, np.nan), np.full(2, 400.0), np.full(30, 900.0)])
        hips = np.column_stack([np.where(np.isnan(hy), np.nan, 300.0), hy])
        assert drops(climber_of(hips)) == []

    def test_fall_at_the_end_of_the_clip_is_a_drop(self):
        hy = np.concatenate([np.full(60, 400.0), np.linspace(400, 560, 10)])
        assert len(drops(climber_of(np.column_stack([np.full(len(hy), 300.0), hy])))) == 1

    def test_fall_at_the_end_with_a_missed_frame_is_still_a_drop(self):
        hy = np.concatenate([np.full(60, 400.0), np.linspace(400, 560, 10)])
        hy[-3] = np.nan
        hips = np.column_stack([np.where(np.isnan(hy), np.nan, 300.0), hy])
        assert len(drops(climber_of(hips))) == 1

    def test_attempt_ends_at_the_last_drop(self):
        hy = np.concatenate([np.full(60, 400.0), np.full(30, 900.0), np.full(90, 400.0), np.full(30, 900.0)])
        assert attempt_end(climber_of(np.column_stack([np.full(len(hy), 300.0), hy]))) == pytest.approx(179 / FPS, abs=0.2)

    def test_no_drop_no_end(self):
        assert attempt_end(climber_of(np.column_stack([np.full(60, 300.0), np.full(60, 400.0)]))) is None


def test_still_hand_makes_a_rest():
    n = 60
    hips = np.column_stack([np.full(n, 300.0), np.full(n, 600.0)])
    hand = np.column_stack([np.linspace(100, 700, n), np.full(n, 400.0)])
    hand[20:50] = [240, 380]
    rs = [r for r in rests(climber_of(hips, {15: hand, 17: hand, 19: hand})) if r.limb == "LH"]
    assert len(rs) == 1
    assert rs[0].start == pytest.approx(20 / FPS, abs=0.15) and rs[0].end == pytest.approx(50 / FPS, abs=0.15)
    assert rs[0].xy == pytest.approx([240, 380], abs=1)


def test_attempt_rests_leave_out_the_mat_and_after_the_end():
    hy = np.concatenate([np.full(60, 900.0), np.full(90, 400.0), np.full(60, 900.0)])
    hips = np.column_stack([np.full(len(hy), 300.0), hy])
    hand = np.column_stack([np.full(len(hy), 260.0), np.where(hy > 800, hy + 20, hy - 100)])
    c = climber_of(hips, {15: hand, 17: hand, 19: hand})
    starts = [r.start for r in attempt_rests(c) if r.limb == "LH"]
    assert starts and all(60 / FPS - 0.2 <= s < 150 / FPS for s in starts)


def test_raised_hand_at_a_low_start_is_kept():
    hy = np.concatenate([np.full(60, 860.0), np.full(30, 900.0)])
    hips = np.column_stack([np.full(len(hy), 300.0), hy])
    hand = np.column_stack([np.full(len(hy), 260.0), hy - 120])
    c = climber_of(hips, {15: hand, 17: hand, 19: hand})
    assert any(r.limb == "LH" for r in attempt_rests(c))


def test_hand_hanging_while_standing_is_left_out():
    hips = np.column_stack([np.full(90, 300.0), np.full(90, 900.0)])
    hand = np.column_stack([np.full(90, 260.0), np.full(90, 920.0)])
    c = climber_of(hips, {15: hand, 17: hand, 19: hand})
    assert not any(r.limb == "LH" for r in attempt_rests(c))


def rest(limb, start, end, x, y=0.0, vis=0.9):
    return Rest(limb, start, end, np.array([x, y], float), vis)


class TestCompare:
    def test_shared_sequence_skips_holds_only_one_attempt_uses(self):
        a = [rest("RH", 0, 1, 0), rest("LH", 1, 2, 100), rest("RH", 2, 3, 200)]
        b = [rest("RH", 0, 1, 5), rest("RH", 1, 2, 150), rest("RH", 2, 3, 205)]
        assert shared_sequence(a, b, 25) == [(0, 0), (2, 2)]

    def test_same_limb_is_required(self):
        assert shared_sequence([rest("RH", 0, 1, 0)], [rest("LH", 0, 1, 0)], 25) == []

    def test_split_is_the_foot_that_leaves_a_shared_hold_first(self):
        a = [rest("LF", 5, 11, 0), rest("RF", 5, 7, 300)]
        b = [rest("LF", 5, 7, 5), rest("RF", 5, 8.5, 300)]
        s = find_split(a, b, 4, 4, 25)
        assert s.limb == "LF" and s.leaves_first == "b" and s.b_end == 7

    def test_no_split_when_both_stay_about_as_long(self):
        assert find_split([rest("LF", 5, 7, 0)], [rest("LF", 5, 7.3, 0)], 4, 4, 25) is None

    def test_continued_rests_on_one_hold_count_as_one(self):
        a = [rest("LF", 5, 7, 0), rest("LF", 7.2, 10, 10)]
        b = [rest("LF", 5, 7, 0)]
        assert find_split(a, b, 4, 4, 25).a_end == 10

    def test_compare_finds_split_after_the_last_shared_hand(self):
        a = [rest("LF", -2, -1.5, 300), rest("RH", 0, 2, 0), rest("LF", 3, 9, 300)]
        b = [rest("LF", -2, -0.5, 300), rest("RH", 0, 2, 0), rest("LF", 3, 4, 300)]
        r = compare(a, b, TORSO)
        assert len(r.shared_hands) == 1
        assert r.split.a_start == 3

    def test_no_shared_hands_means_no_split(self):
        assert compare([rest("RH", 0, 2, 0)], [rest("RH", 0, 2, 900)], TORSO).split is None


def test_frames_between_skips_to_the_start_and_keeps_clip_indices(tmp_path):
    import cv2

    from climb_pose_analyzer.replay.video import frames_between

    video = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(30):
        out.write(np.full((64, 64, 3), i * 8, np.uint8))
    out.release()
    got = [(i, round(t, 2)) for i, t, _ in frames_between(video, 1.0, 2.0)]
    assert got[0] == (10, 1.0) and got[-1] == (20, 2.0)
    assert len(got) == 11
