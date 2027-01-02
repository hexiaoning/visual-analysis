import unittest

import cv2
import numpy as np

from portrait_self_exposure_1125 import bank, exposure, infer


class SelfExposureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1125)
        self.target, self.donor = [
            cv2.GaussianBlur(rng.normal(128, 40, (128, 128)).astype('f'), (0, 0), 1)
            for _ in range(2)]
        self.v = np.float32([6, 2])
        self.mask = np.ones_like(self.target)

    def test_symmetric(self):
        np.testing.assert_allclose(exposure(self.target, self.v),
                                   exposure(self.target, -self.v), atol=.0001)

    def test_flat_measurement(self):
        out = infer(self.mask * 80, self.donor, self.v, self.mask)
        np.testing.assert_allclose(out, 80, atol=.001)

    def test_transfer(self):
        y = exposure(self.target, self.v)
        out = infer(y, self.donor, self.v, self.mask)
        self.assertEqual(out.shape, (2, 128, 128))
        for a in out:
            self.assertLess(np.mean((a-self.target)**2), np.mean((y-self.target)**2))

    def test_invalid(self):
        for v, mask in [([np.nan, 1], self.mask), ([90, 1], self.mask),
                        (self.v, self.mask*0), (self.v, self.mask[:30])]:
            with self.assertRaises(ValueError):
                infer(self.target, self.donor, v, mask)
        with self.assertRaises(ValueError):
            bank(self.target, np.zeros((2, 3)), self.target, self.target, self.mask)