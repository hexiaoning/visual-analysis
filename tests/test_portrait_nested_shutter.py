import unittest

import numpy as np

from portrait_nested_shutter import orient_children, trajectories


class NestedShutterTest(unittest.TestCase):
    def test_boundary_minimum(self):
        levels = np.arange(16, dtype='f').reshape(4, 4, 1, 1)
        original = np.broadcast_to(levels, (4, 4, 192, 192))
        mixed = original.copy()
        mixed[::2] = mixed[::2, ::-1].copy()
        np.testing.assert_array_equal(orient_children(mixed), original)
        np.testing.assert_array_equal(orient_children(mixed[::-1]), original[::-1, ::-1])

    def test_no_motion(self):
        rng = np.random.default_rng(70)
        frames = rng.integers(0, 256, (4, 512, 512, 3), np.uint8)
        result = list(trajectories(frames, lambda x: np.stack([x]*4)))
        self.assertEqual(len(result), 3)
        for seq in result:
            np.testing.assert_array_equal(seq, frames)

    def test_no_wrap(self):
        frames = np.full((4, 512, 512, 3), 246, np.uint8)
        for seq in trajectories(frames, lambda x: np.stack([x+.4]*4)):
            self.assertEqual(np.min(seq), 255)

    def test_validation(self):
        with self.assertRaises(ValueError):
            orient_children(np.full((4, 4, 192, 192), np.nan))
        with self.assertRaises(ValueError):
            orient_children(np.zeros((4, 3, 192, 192)))
        with self.assertRaises(ValueError):
            list(trajectories([], None))