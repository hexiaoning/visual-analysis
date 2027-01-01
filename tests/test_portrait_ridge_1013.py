import unittest

import cv2
import numpy as np

from portrait_ridge_1013 import normal_map, variants


class RidgeTests(unittest.TestCase):
    def test_no_supported_motion(self):
        yy, xx = np.indices((512, 512), dtype='f')
        grid = np.stack((xx, yy), -1)
        np.testing.assert_array_equal(normal_map(xx, xx), grid)
        a = np.full((512, 512, 3), 128, 'uint8')
        np.testing.assert_array_equal(variants(a, a), np.stack([a]*4))
        with self.assertRaises(ValueError):
            variants(a[:, :500], a)

    def test_shift_direction_and_stability(self):
        a = np.zeros((512, 512, 3), 'uint8')
        a[:, 220:] = 180
        b = np.roll(a, 4, axis=1)
        q = normal_map(a[..., 0].astype('f'), b[..., 0].astype('f'))
        self.assertGreater(q[256, 220, 0], 220.)
        self.assertTrue((np.diff(q[..., 0], axis=1)>0.).all())
        original = b.copy()
        result = variants(a, b)
        np.testing.assert_array_equal(b, original)
        np.testing.assert_array_equal(result[0], b)
        self.assertLess(cv2.norm(a, result[1], cv2.NORM_L1), cv2.norm(a, b, cv2.NORM_L1))

    def test_screen_skips_texture(self):
        raw = np.random.default_rng(7).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        prior = cv2.GaussianBlur(raw, (0, 0), 3.)
        q = variants(raw, prior, screen=True)
        np.testing.assert_array_equal(q[:2], q[2:])