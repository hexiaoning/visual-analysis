import unittest

import cv2
import numpy as np

from portrait_internal_scale import _fit, _shutter, alternatives


class InternalScaleTest(unittest.TestCase):
    def test_shutter_orientation(self):
        for axis in ([5, 0], [-7., 8.]):
            k = _shutter(axis, .85)
            np.testing.assert_allclose(k.sum(), 1., atol=1.e-6)
            self.assertGreaterEqual(k.min(), 0)
            np.testing.assert_allclose(k, _shutter(axis, -.85)[::-1, ::-1], atol=1.e-6)
            y, x = np.indices(k.shape)
            for u in [x, y]:
                self.assertAlmostEqual(np.sum(k*u), 16., places=4)

    def test_known_motion(self):
        rng = np.random.default_rng(17)
        y = rng.uniform(20, 235, (180, 180)).astype('f')
        y = cv2.GaussianBlur(y, (5, 5), .9)
        inverse = _fit([y], (5, 0), 0., 1.25)
        self.assertAlmostEqual(inverse.sum(), 0., places=5)
        z = cv2.filter2D(y, -1, _shutter((5, 0), 0.))
        corrected = z+cv2.filter2D(z, -1, inverse)
        self.assertLess(np.mean(abs(corrected-y)), np.mean(abs(z-y)))

    def test_flat_and_contract(self):
        x = np.full((256, 256, 3), (10, 35, 42), dtype=np.uint8)
        out = alternatives(x)
        self.assertEqual(out.shape, (25, 256, 256, 3))
        self.assertTrue((out == x).all())
        with self.assertRaises(ValueError):
            alternatives(x, noise=0)
        with self.assertRaises(ValueError):
            alternatives(x[:, :, 0])
