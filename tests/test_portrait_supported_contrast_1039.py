import unittest
import numpy as np
from portrait_supported_contrast_1039 import interpolate, mix, normalize, render


class TestContrast(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(39).integers(0, 256, (512, 512, 3), dtype=np.uint8)

    def test_identity(self):
        a = render(self.x, self.x, self.x)
        np.testing.assert_array_equal(a, np.stack([self.x] * 3))

    def test_constant_prior_blocks_new_high_bands(self):
        flat = np.full_like(self.x, 120)
        mid, gain, supported = render(flat, flat, self.x)
        np.testing.assert_array_equal(gain, mid)
        np.testing.assert_array_equal(supported, mid)

    def test_tone(self):
        black = np.zeros_like(self.x)
        self.assertTrue((render(255-black, black, black) == 153).all())

    def test_malformed(self):
        for bad in (self.x.astype(float), self.x[1:], self.x[..., 0]):
            with self.assertRaises(ValueError):
                render(self.x, bad, self.x)

    def test_constant_normalization(self):
        a = np.full_like(self.x, 100)
        b = np.full_like(self.x, 150)
        out = normalize(a, a, b)
        np.testing.assert_array_equal(out[0], b)
        self.assertTrue((out[1:] == 110).all())

    def test_relative_texture(self):
        a = np.full_like(self.x, 120)
        restored, toned, adjusted, locked = normalize(a, a, self.x)
        self.assertLess(adjusted.std(), toned.std())
        self.assertLess(locked.std(), adjusted.std())
        np.testing.assert_array_equal(restored, self.x)

    def test_interpolation_identity(self):
        np.testing.assert_array_equal(interpolate(self.x, self.x, self.x), np.stack([self.x]*4))

    def test_group_by_origin(self):
        ok = dict(clear=True, detector=.9, eye=.8, train=.8)
        bad = dict(ok, clear=False)
        pools = [[self.x], [self.x]]
        self.assertEqual(mix(self.x, pools, [dict(rows=[ok])] * 2), [[0, 0]])
        self.assertEqual(mix(self.x, pools, [dict(rows=[bad]), dict(rows=[ok])]), [[1, 0]])
        self.assertEqual(mix(self.x, pools, [dict(rows=[bad])] * 2), [])
        with self.assertRaises(ValueError):
            mix(self.x, pools, [dict(rows=[bad])])