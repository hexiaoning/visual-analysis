import unittest

import cv2
import numpy as np

from portrait_curve_estimate_1221 import fit, kernel, recover
from portrait_radiometric_bank_1210 import replay


class CurveTests(unittest.TestCase):
    def test_pair_symmetry(self):
        for p, a in ((.19, 0.), (0., 1.)):
            k = kernel(21., .6, 4.2, p, a)
            self.assertAlmostEqual(float(k.sum()), 1.)
            self.assertGreaterEqual(k.min(), 0.)
            self.assertGreater(np.linalg.norm(k-k[::-1, ::-1]), .1)
            u = np.arange(33)-16
            self.assertLess(abs((u*k).sum()), .001)
            self.assertLess(abs((u[:, None]*k).sum()), .001)

    def test_reject(self):
        for invalid in ((-1., 0., 2., 0., 0.), (15., 0., 2., .8, 0.),
                        (15., 0., np.nan, 0., 1.)):
            with self.assertRaises(ValueError):
                kernel(*invalid)
        self.assertIsNone(recover(np.full((512, 512, 3), 10, 'u1'))[0])

    def test_blind_fit(self):
        rng = np.random.default_rng(123)
        a = rng.integers(20, 234, (512, 512, 3), dtype='u1')
        a = cv2.GaussianBlur(a, (5, 5), .9)
        for pivot, arc in ((-.14, 0.), (0., 1.)):
            p = fit(replay(a, kernel(18., .87, 3.3, pivot, arc), 1.7))
            self.assertIsNotNone(p)
            self.assertAlmostEqual(p[0], 18., delta=.6)
            self.assertAlmostEqual(p[1], .87, delta=.07)
            self.assertAlmostEqual(p[3], pivot, delta=.04)
            self.assertEqual(p[4], arc)