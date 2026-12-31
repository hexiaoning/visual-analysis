import unittest

import numpy as np

from portrait_crossed_regions import crossed, upper_weight


class CrossedRegions(unittest.TestCase):
    def setUp(self):
        self.a, self.b = np.random.default_rng(3).integers(
            0, 256, (2, 512, 512, 3), dtype=np.uint8)

    def test_endpoints_and_sum(self):
        x, y = crossed(self.a, self.b)
        np.testing.assert_array_equal(x[:253], self.a[:253])
        np.testing.assert_array_equal(x[307:], self.b[307:])
        np.testing.assert_array_equal(x.astype(int)+y, self.a.astype(int)+self.b)
        np.testing.assert_array_equal(crossed(self.a, self.a)[0], self.a)

    def test_continuity_and_symmetry(self):
        w = upper_weight(self.a, self.b)
        np.testing.assert_array_equal(w, upper_weight(self.b, self.a))
        self.assertTrue((np.diff(w, axis=0) <= 0).all())
        self.assertLessEqual(np.abs(np.diff(w, axis=1)).max(), .063)

    def test_avoids_conflict(self):
        a = np.zeros_like(self.a)
        b = a.copy()
        b[275:286] = 255
        self.assertGreater(abs(float(upper_weight(a,b)[280,256,0])-.5), .4)

    def test_invalid(self):
        for image in (self.a[1:], self.a.astype(float)):
            with self.assertRaises(ValueError):
                crossed(self.a, image)
