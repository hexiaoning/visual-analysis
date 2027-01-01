import unittest

import cv2
import numpy as np

from portrait_cross_axis_1070 import recover, profile


class DirectionalRecovery(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaises(ValueError):
            recover(np.zeros((512, 512), 'uint8'))

    def test_uniform(self):
        pic = np.full((512, 512, 3), 130, 'uint8')
        for a in recover(pic):
            np.testing.assert_array_equal(pic, a)

    def test_horizontal(self):
        y = np.random.default_rng(3).normal(128., 20., size=(512, 512)).astype('f')
        blur = cv2.GaussianBlur(y, (19, 1), 2.5)
        p = profile(blur)
        self.assertLess(p[1, 0], p[1, 6])
        src = cv2.cvtColor(blur.astype('uint8'), cv2.COLOR_GRAY2BGR)
        restored, control = recover(src)
        self.assertFalse(np.array_equal(restored, control))
        for pic in (restored, control):
            self.assertLessEqual(np.abs(pic.astype(int)-src).max(), 24)
        a, b = (profile(x[:, :, 0].astype('f')) for x in (restored, control))
        self.assertGreater(a[1, 0]-a[1, 6], b[1, 0]-b[1, 6])