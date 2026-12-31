import unittest
import numpy as np
from portrait_paired_selector import complement, fit, order


class SelectorTest(unittest.TestCase):
    def test_gain_after_anchor(self):
        h = np.zeros((3, 4, 4), bool)
        h[:, :2, :2] = True
        h[:, 2, 2] = True
        h[:, 3, 3] = True
        self.assertEqual(complement(h, [1, 1, 2], 4, 0), [0, 2, 3])
        self.assertEqual(complement(h, [1, 1, 2], 1, 1), [1])

    def test_balance(self):
        h = np.zeros((5, 4, 3), bool)
        h[:4, 0, 1] = True
        h[4, :2, 2] = True
        self.assertEqual(complement(h, [1, 1, 1, 1, 2], 2, 0), [0, 2])

    def test_replication(self):
        x = np.random.default_rng(1).random((2, 3, 2))
        h = np.zeros((2, 4, 3), bool)
        h[:, :, 2] = True
        w = fit(x, h, [1, 2])
        np.testing.assert_allclose(w, fit(x[[0, 0, 1]], h[[0, 0, 1]], [1, 1, 2]))
        np.testing.assert_array_equal(order(x, w)[:, 0], [2, 2])

    def test_invalid(self):
        h = np.ones((2, 4, 2), bool)
        with self.assertRaises(ValueError):
            complement(h, [1, 2], 3, 0)
        with self.assertRaises(ValueError):
            fit(np.full((2, 2, 2), np.nan), h, [1, 2])
        with self.assertRaises(ValueError):
            order(np.zeros((2, 2, 2)), [0])
