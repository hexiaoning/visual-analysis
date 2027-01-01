import unittest

import cv2
import numpy as np

from portrait_relative_motion_994 import estimate, long_path, response, solve


class TestDirectional(unittest.TestCase):
    def test_constant_preserved(self):
        x = np.full((512, 512, 3), 72, np.uint8)
        path, _ = estimate(x, [x, x])
        np.testing.assert_array_equal(path, [0., 0.])
        for y in solve(x, x, [x, x], np.array([23., -10.])):
            np.testing.assert_array_equal(x, y)

    def test_symmetry(self):
        path = np.array([10., -8.])
        a = response(path, 1.55, 64)
        np.testing.assert_allclose(a, response(-path, -1.55, 64), atol=1.e-6)
        np.testing.assert_allclose(a.conj(), response(path, -1.55, 64), atol=1.e-6)
        self.assertAlmostEqual(a[0, 0].real, 1.)
        self.assertLessEqual(abs(a).max(), 1.+1.e-6)

    def test_known_axis(self):
        x = np.random.default_rng(994).integers(0, 256, (512, 512, 3), dtype='u1')
        for k in [(19, 1), (1, 19)]:
            y = cv2.blur(x, k)
            for estimator in (estimate, long_path):
                path, gain = estimator(y, [x, x])
                self.assertGreater(gain, .1)
                self.assertEqual(np.argmax(np.abs(path)), np.argmax(k))
                self.assertLess(abs(np.linalg.norm(path)-19), 6.)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            response([1., 1.], 3., 64)
        with self.assertRaises(ValueError):
            response([np.nan, 0.], 0., 64)
        with self.assertRaises(ValueError):
            estimate(None, [])