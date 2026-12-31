import unittest

import numpy as np

from portrait_relative_motion import basis, coordinates, endpoints, estimate, replay_choice


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(39).integers(0, 256, (512, 512, 3), dtype=np.uint8)

    def test_identical_and_flat(self):
        v = estimate(self.p, [self.p]*4, np.ones((512, 512), bool))
        self.assertEqual(v.shape, (4, 32, 32, 2))
        self.assertFalse(v.any())
        axes = basis([np.stack([v, v])])
        for x in endpoints(self.p, axes[0]):
            np.testing.assert_array_equal(x, self.p)
        scores, baseline = replay_choice(self.p, self.p, axes)
        np.testing.assert_allclose(scores, baseline, atol=1.e-5)

    def test_basis_and_bounds(self):
        a = np.zeros((32, 32, 2), dtype='f')
        a[10:20, 8:24, 0] = 2
        seq = np.stack([a, -a, a, -a])[None]
        modes = basis([seq], count=2)
        np.testing.assert_allclose(np.abs(modes[0]), a, atol=1.e-4)
        self.assertFalse(modes[1].any())
        left, right = coordinates(a, 50.)
        grid = np.indices((512, 512), dtype='f')[::-1].transpose(1, 2, 0)
        np.testing.assert_allclose((left+right)/2, grid, atol=.0001)
        field = left-grid
        self.assertLessEqual(sum(np.abs(np.diff(field, axis=j)).max() for j in (0, 1)), .551)
        self.assertTrue((field[:2] == 0).all())

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            basis([])
        with self.assertRaises(ValueError):
            coordinates(np.zeros((32, 32, 2)), np.nan)
        with self.assertRaises(ValueError):
            estimate(self.p, [], np.ones((512, 512), bool))
