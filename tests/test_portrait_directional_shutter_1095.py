import unittest
import numpy as np
from portrait_directional_shutter_1095 import example, generate, modes, signature


class DirectionalTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(95).integers(0, 256, (512, 512), dtype='uint8')
        self.raw = np.repeat(self.x[..., None], 3, axis=-1)
        self.valid = np.ones(self.x.shape, dtype='f')
        self.bank = np.tile(np.r_[signature(self.x), [10., 2., -10., -2., 0., 0., 0., 0.]], (8, 1))

    def test_sign_invariance(self):
        axis = modes(self.x, self.bank)
        self.bank[::2, 32:] *= -1
        np.testing.assert_allclose(modes(self.x, self.bank), axis)
        self.assertLess(axis[0, 0]@axis[0, 1], 0)
        self.assertLess(np.abs(axis[1]).max(), 1e-5)

    def test_common_motion(self):
        self.bank[:, 32:] = 8.
        np.testing.assert_allclose(abs(modes(self.x, self.bank)[0]), 2., atol=1e-5)

    def test_support(self):
        self.valid[:, :256] = 0.
        z, _ = generate(self.raw, self.raw, self.valid, self.bank)
        self.assertEqual(z.shape, (9, 512, 512, 3))
        np.testing.assert_array_equal(z[0], self.raw)
        self.assertFalse((z[:, :, :256] != self.raw[:, :256]).any())
        self.assertTrue((z[1, :, 256:] != z[4, :, 256:]).any())

    def test_zero_motion(self):
        self.bank[:, 32:] = 0.
        z, _ = generate(self.raw, self.raw, self.valid, self.bank)
        self.assertFalse((z != self.raw).any())

    def test_training(self):
        data = np.repeat(self.x[None], 5, axis=0)
        row = example(data)
        self.assertEqual(row.shape, (40,))
        self.assertLess(np.abs(row[32:]).max(), .01)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            example(self.x)
        with self.assertRaises(ValueError):
            signature(self.raw)
        self.bank[0, 0] = np.nan
        with self.assertRaises(ValueError):
            modes(self.x, self.bank)