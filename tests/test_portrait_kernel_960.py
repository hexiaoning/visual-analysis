import unittest

import cv2
import numpy as np

from portrait_kernel_960 import adaptive_inverse, inverse, kernel, rank, transfer


class KernelTests(unittest.TestCase):
    def test_conservation(self):
        for angle in (.15, .95, 2.1):
            k = kernel(31, angle)
            self.assertAlmostEqual(float(k.sum()), 1., places=5)
            self.assertGreaterEqual(k.min(), 0)
            np.testing.assert_allclose(k, k[::-1, ::-1], atol=1.e-6)

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            kernel(-1, .5)

    def test_phase(self):
        x = np.random.default_rng(960).normal(size=(128, 128)).astype('f')
        k = kernel(13, .78)
        a = np.fft.irfft2(np.fft.rfft2(x)*transfer(k, 128))
        b = cv2.filter2D(x, -1, k)
        np.testing.assert_allclose(a[18:-18, 18:-18], b[18:-18, 18:-18], atol=1.e-5)

    def test_known_path(self):
        x = np.random.default_rng(960).normal(100., 30., (512, 512)).astype('f')
        a = cv2.filter2D(x, -1, kernel(16, np.deg2rad(65)))
        self.assertEqual(rank(a)[0][:2], (16, 65))

    def test_noise_guard(self):
        with self.assertRaises(ValueError):
            adaptive_inverse(None, (8, 30), np.nan)
        x = np.full((512, 512, 3), 127, dtype=np.uint8)
        np.testing.assert_array_equal(adaptive_inverse(x, (10, 40), 2.), x)

    def test_constant(self):
        x = np.full((512, 512, 3), 77, dtype=np.uint8)
        y, rms = inverse(x, (20, 80))
        np.testing.assert_array_equal(y, x)
        self.assertLess(rms, .001)