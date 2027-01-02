import unittest
import numpy as np
from portrait_ridge_contrast_1104 import generate


class RidgeContrast(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(104)
        self.raw = self.rng.integers(0, 256, (512, 512, 3), 'uint8')
        self.pred = self.rng.normal(128, 10, (4, 512, 512)).astype('f')
        self.mask = np.ones((512, 512), 'f')

    def test_support_and_range(self):
        self.mask[:220] = 0
        a = generate(self.raw, self.pred, self.mask)
        self.assertEqual(a.shape, (8, 512, 512, 3))
        self.assertTrue(np.all(a[:, :220] == self.raw[:220]))
        self.assertLessEqual(np.abs(a.astype(int)-self.raw).max(), 32)

    def test_reversing_modes(self):
        a = generate(self.raw, self.pred, self.mask)
        b = generate(self.raw, self.pred[::-1], self.mask)
        self.assertLessEqual(np.abs(a[::2].astype(int)-b[1::2]).max(), 1)

    def test_constant(self):
        self.raw.fill(132)
        self.pred.fill(142)
        self.assertTrue(np.all(generate(self.raw, self.pred, self.mask) == 132))

    def test_invalid(self):
        self.pred[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            generate(self.raw, self.pred, self.mask)