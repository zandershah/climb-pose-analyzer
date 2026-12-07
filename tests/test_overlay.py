import numpy as np

from climb_pose_analyzer.overlay import GHOST_DIM_FACTOR, _dim_frame


class TestDimFrame:
    def test_dims_by_factor(self):
        frame = np.full((2, 2, 3), 200, dtype=np.uint8)
        dimmed = _dim_frame(frame, 0.25)
        assert dimmed.dtype == np.uint8
        assert dimmed.shape == frame.shape
        assert np.all(dimmed == 50)

    def test_never_exceeds_original_value(self):
        # Guards against the uint8 cast ever wrapping/overflowing -- factor
        # < 1 and the upcast-to-float32-before-multiply means this should
        # never happen, but it's cheap to pin down directly.
        frame = np.full((2, 2, 3), 255, dtype=np.uint8)
        dimmed = _dim_frame(frame, GHOST_DIM_FACTOR)
        assert np.all(dimmed <= frame)

    def test_does_not_mutate_input(self):
        frame = np.full((2, 2, 3), 200, dtype=np.uint8)
        _dim_frame(frame, 0.5)
        assert np.all(frame == 200)


class TestGhostComposition:
    def test_hstack_puts_original_on_the_left(self):
        # Pins down the compositing order render_ghost_view relies on:
        # np.hstack([frame, ghost]) -- original footage first (left half),
        # annotated/dimmed copy second (right half).
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        ghost = np.full((2, 2, 3), 255, dtype=np.uint8)

        composed = np.hstack([frame, ghost])

        assert composed.shape == (2, 4, 3)
        assert np.all(composed[:, :2] == 0)
        assert np.all(composed[:, 2:] == 255)
