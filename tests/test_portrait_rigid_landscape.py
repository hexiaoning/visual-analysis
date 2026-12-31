import unittest

import numpy as np

from portrait_branches import measured_features
from portrait_curved_exposure import paths, invert
from portrait_rigid_landscape import landscape, offset, shift


class PhaseCoverTest(unittest.TestCase):
    def test_scores(self):
        p, q = np.random.default_rng(432).integers(0, 256, (2, 512, 512, 3), 'uint8')
        mask = np.ones((512, 512), 'f')
        mask[230:245, 113:360] = .3
        a = landscape(p, q, mask, 5)
        for dx, dy in [(0, 0), (3, -2), (-5, 5)]:
            u, v = measured_features([p, shift(q, (dx, dy))], mask)
            self.assertAlmostEqual(float(a[dy+5, dx+5]), float(u@v), places=5)

    def test_inverted_shift(self):
        p = np.random.default_rng(327).integers(0, 256, (512, 512, 3), 'uint8')
        q = shift(p, (-4, 6))
        self.assertEqual(offset(landscape(p, q, np.ones(p.shape[:2]), 8)), (4, -6))
        self.assertEqual(offset(np.zeros((7, 7))), (0, 0))

    def test_bad_mask(self):
        p = np.zeros((512, 512, 3), 'uint8')
        with self.assertRaises(ValueError):
            landscape(p, p, np.zeros((512, 512)))
        with self.assertRaises(ValueError):
            offset(np.zeros((2, 2)))

    def test_motion(self):
        v = np.random.default_rng(635).normal(size=(32, 32, 2)).astype('f')
        for a, c in [(.85, 0.), (0., -.95), (-.5, .3)]:
            p = paths(v, a, c)
            np.testing.assert_allclose(p.mean(0), 0., atol=1.e-6)
            np.testing.assert_allclose(p[-1]-p[0], v, atol=1.e-6)
            np.testing.assert_allclose(paths(-v, -a, -c), p[::-1], atol=1.e-6)

    def test_constant(self):
        v = np.ones((256, 256, 2), 'f')
        y = np.full((256, 256), 76., 'f')
        np.testing.assert_array_equal(invert(y, paths(v, .5, .2)), y)
        with self.assertRaises(ValueError):
            paths(v, 1.2, .1)
        with self.assertRaises(ValueError):
            invert(y, paths(v, 0., 0.), 0)