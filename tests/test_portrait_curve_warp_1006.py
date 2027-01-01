import unittest
import numpy as np
from portrait_curve_warp_1006 import field, landmarks, render, warp


class CurveRegistration(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(17).uniform(125, 390, (98, 2)).astype('f')
        self.p[60:68] = [193, 240]
        self.p[68:76] = [319, 240]

    def test_identity(self):
        a = np.random.default_rng(21).integers(256, size=(512, 512, 3), dtype='uint8')
        np.testing.assert_array_equal(warp(a, self.p, self.p), a)
        for b in render(a, a, self.p, self.p):
            np.testing.assert_array_equal(b, a)

    def test_inverse_direction(self):
        a = field(self.p+[5, -4], self.p)
        self.assertGreater(a[240, 193, 0], 3.)
        self.assertLess(a[240, 193, 1], -2.)

    def test_bound(self):
        a = field(self.p[::-1], self.p)
        slopes = [np.linalg.norm(np.diff(a, axis=i), axis=2).max()for i in (0, 1)]
        self.assertLessEqual(np.hypot(*slopes), .8001)

    def test_bad(self):
        with self.assertRaises(ValueError):
            landmarks(self.p[:95])
        with self.assertRaises(ValueError):
            field(self.p, self.p*np.nan)