import unittest

import cv2
import numpy as np

from portrait_elastic_991 import CROP, admissible, fit, objective, target


class TestElastic(unittest.TestCase):
    def test_adjoint(self):
        rng = np.random.default_rng(991)
        x, y, delta = rng.normal(size=(3, 352, 352))
        ref = target(y, 1.6)
        _, jac = objective(x, ref, 1.6)
        def score(eps):
            return objective(x+eps*delta, ref, 1.6)[0]
        self.assertAlmostEqual(float(np.sum(jac*delta)), (score(.0001)-score(-.0001))/.0002, places=7)

    def test_warp_limits(self):
        field = np.zeros((352, 352, 2), 'f')
        self.assertTrue(admissible(field))
        field[..., 0] = 17.
        self.assertFalse(admissible(field))
        field[:] = 0.
        field[12, 20, 1] = 1.
        self.assertFalse(admissible(field))
        field[12, 20, 1] = np.nan
        self.assertFalse(admissible(field))

    def test_recover_geometry(self):
        rng = np.random.default_rng(991)
        x = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        x = cv2.GaussianBlur(x, (0, 0), 2.)
        y = np.roll(x, (2, -2), axis=(0, 1))
        results, trace = fit(x, x, y)
        for before, after, magnitude in trace:
            self.assertGreaterEqual(after, before)
            self.assertLessEqual(magnitude, 16.)
        mask = np.ones(x.shape[:2], bool)
        mask[CROP] = False
        np.testing.assert_array_equal(results[-1][mask], y[mask])
        def error(z):
            return abs(z[195:410, 135:370].astype(float)-x[195:410, 135:370]).mean()
        self.assertLess(error(results[-1]), .6*error(y))

    def test_flat_prior(self):
        x = np.full((512, 512, 3), 138, np.uint8)
        images, trace = fit(x, x, x)
        self.assertEqual(trace[-1][-1], 0.)
        np.testing.assert_array_equal(images[1], x)
        with self.assertRaises(ValueError):
            fit(x[:2], x, x)