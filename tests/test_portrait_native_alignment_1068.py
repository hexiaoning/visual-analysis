import unittest

import numpy as np

from portrait_native_alignment_1068 import shutter, candidates, restore
from portrait_supported_crop import supported_crop


class NativeAlignment(unittest.TestCase):
    def test_exposure(self):
        a = shutter([9, -3], .85)
        self.assertAlmostEqual(float(a.sum()), 1, places=6)
        np.testing.assert_allclose(a, shutter([9, -3], -.85)[::-1, ::-1], atol=1e-6)
        self.assertGreater((a * (np.arange(len(a))-len(a)//2)).sum(), 1.)

    def test_invalid(self):
        for v in ([81, 0], [0, np.nan], [1]):
            with self.assertRaises(ValueError):
                shutter(v, 0)

    def test_constant(self):
        a = np.full((100, 100), 127, 'f')
        np.testing.assert_allclose(restore(a, shutter([7, 3], .85)), 0., atol=.001)

    def test_support(self):
        x = np.random.default_rng(1).integers(256, size=(320, 320, 3), dtype='uint8')
        m = [[1.2, -.2, 55], [.2, 1.2, 10]]
        raw, mask = supported_crop(x, m)
        a = candidates(x, m)
        self.assertEqual(a.shape, (5, 512, 512, 3))
        np.testing.assert_array_equal(a[0], raw)
        for z in a:
            np.testing.assert_array_equal(z[mask < 1], raw[mask < 1])
        self.assertFalse(np.array_equal(a[3], a[4]))