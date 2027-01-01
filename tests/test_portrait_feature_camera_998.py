import unittest
import numpy as np
import cv2
from portrait_feature_camera_998 import exposure, refine, restore, fit_cameras, candidates


class CameraTest(unittest.TestCase):
    def test_kernel(self):
        for theta in (0., .8, 1.57):
            k = exposure(19, theta, 1.5)
            self.assertAlmostEqual(float(k.sum()), 1., places=5)
            np.testing.assert_allclose(k, k[::-1, ::-1], atol=1e-7)

    def test_motion(self):
        p = np.random.default_rng(12).uniform(0, 255, (512, 512)).astype('f')
        k = exposure(19, 0., 1.5)
        s = cv2.filter2D(p, -1, k)
        for score, params, x, y in fit_cameras(s, p):
            self.assertEqual((params, x, y), ((19., 0., 1.5), 0, 0))
        q = refine(s, p+10., k)
        self.assertLess(np.abs(cv2.filter2D(q, -1, k)-s).mean(), 2.)

    def test_constant(self):
        p = np.full((512, 512, 3), 105, 'uint8')
        for candidate in restore(p, p, p)[0]:
            np.testing.assert_array_equal(candidate, p)

    def test_validation(self):
        with self.assertRaises(ValueError):
            exposure(-1, 0, 1)
        with self.assertRaises(ValueError):
            candidates(np.zeros((3, 2)), None)