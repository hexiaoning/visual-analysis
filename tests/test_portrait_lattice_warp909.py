import unittest

import cv2
import numpy as np

from portrait_lattice_warp909 import lattice, warp, contour_gain


class LocalShutterTests(unittest.TestCase):
    def test_shift_changes_sign(self):
        x = np.random.default_rng(4).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        x = cv2.GaussianBlur(x, (9, 9), 1.5)
        source = np.roll(x, 6, axis=1)
        source[256:] = np.roll(x[256:], -6, axis=1)
        field = lattice(x, source)
        self.assertGreater(field[2, 3, 0], 4)
        self.assertLess(field[5, 3, 0], -4)
        self.assertLess(abs(field[2, 3, 1]), .2)
        restored = warp(source, field)
        def error(y):
            return np.abs(y.astype(float)-x)[120:390, 140:360].mean()
        self.assertLess(error(restored), .6*error(source))
        np.testing.assert_array_equal(warp(x, field, 0), x)

    def test_weak_and_invalid(self):
        x = np.full((512, 512, 3), 35, dtype=np.uint8)
        field = lattice(x, x)
        self.assertFalse(field.any())
        for strength in (-2., np.nan, 1.5):
            with self.assertRaises(ValueError):
                warp(x, field, strength)
        for v in (17., np.inf, np.nan):
            field[2, 3, 0] = v
            with self.assertRaises(ValueError):
                warp(x, field)
        with self.assertRaises(ValueError):
            lattice(x, x[..., 0])

    def test_contour_gain(self):
        x = np.full((512, 512, 3), 70, dtype=np.uint8)
        np.testing.assert_array_equal(contour_gain(x, 1.), x)
        x[:, 256:] = 180
        out = contour_gain(x, 1.2)
        self.assertLess(out[100, 254, 0], 70)
        self.assertGreater(out[100, 257, 0], 180)
        self.assertLessEqual(np.max(abs(out.astype(int)-x)), 24)
        with self.assertRaises(ValueError):
            contour_gain(x, np.nan)
