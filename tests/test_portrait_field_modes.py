import unittest

import numpy as np

from portrait_field_modes import fit_field, modes


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.random.default_rng(40).normal(120, 24, (192, 192)).astype('f')

    def test_translation_removed(self):
        target = np.stack([np.roll(self.gray, d, axis=0) for d in (-4, -1, 2, 4)])
        coeff = fit_field(self.gray, target)
        self.assertEqual(coeff.shape, (4, 10, 10, 16))
        np.testing.assert_allclose(coeff, 0, atol=1e-5)

    def test_order_and_center(self):
        fields = np.random.default_rng(3).normal(0, .01, (5, 4, 10, 10, 16)).astype('f')
        mean, ds = modes(self.gray, fields)
        other, reversed_ds = modes(self.gray, fields[:, ::-1])
        np.testing.assert_allclose(mean, other, atol=1e-5)
        for a, b in zip(ds, reversed_ds):
            self.assertGreater(np.std(a), .01)
            self.assertLess(min(np.std(a-b), np.std(a+b)), 1e-3)
        self.assertTrue(np.all(ds[:, :48] == 0))
        _, flat = modes(self.gray, np.repeat(fields[:, :1], 4, axis=1))
        self.assertFalse(flat.any())

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            modes(self.gray, np.zeros((4, 4, 16)))
        with self.assertRaises(ValueError):
            fit_field(self.gray, np.full((4, 192, 192), np.nan))
