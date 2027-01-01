import unittest

import numpy as np
from portrait_band_requirements import requirements


class BandRequirementsTest(unittest.TestCase):
    def test_collinear(self):
        r = np.array([0., .1, 1., 2.])
        d, ok = requirements(2*r/(1+r*r), r, .35)
        np.testing.assert_allclose(d, [.625, .525, 0., .4], atol=1.e-8)
        np.testing.assert_array_equal(ok, [False, True, True, True])

    def test_unit_threshold(self):
        d, ok = requirements([0., -1., 1.], 1., 1.)
        np.testing.assert_allclose(d, [np.sqrt(2.), 2., 0.])
        np.testing.assert_array_equal(ok, [False, False, True])

    def test_dense_search(self):
        rng = np.random.default_rng(12)
        r, cos = rng.uniform(0., 3., 60), rng.uniform(-1., 1., 60)
        for k in (.2, .35, .9):
            d, _ = requirements(2*r*cos/(1+r*r), r, k)
            norm = np.linspace(.625, 1.6, 30001)
            floor = .5*k*(norm+1/norm)
            for x, c, y in zip(r, cos, d):
                alpha = np.arccos(floor.clip(max=1))
                angle = np.maximum(0., np.arccos(c)-alpha)
                sq = x*x+norm**2-2*x*norm*np.cos(angle)
                estimate = np.sqrt(sq[floor <= 1].clip(min=0)).min()
                self.assertLessEqual(y, estimate+1.e-7)
                self.assertLess(estimate-y, .003)

    def test_invalid(self):
        for args in [(1., 0., .35), (.1, -1., .2), (0., 1., 0.), (np.nan, 1., .2)]:
            with self.assertRaises(ValueError):
                requirements(*args)
