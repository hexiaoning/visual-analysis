import unittest

import numpy as np

from portrait_balanced_edits import balanced_edits


class BalancedEditTests(unittest.TestCase):
    def test_singleton_and_unequal_menus(self):
        result = balanced_edits(bytes(32), [25, 1, 7, 6, 25], 6)
        self.assertEqual(result.shape, (24, 5))
        np.testing.assert_array_equal(result[:, 1], 0)
        for index, width in ((0, 25), (2, 7), (3, 6), (4, 25)):
            counts = np.bincount(result[:, index], minlength=width)
            self.assertEqual(counts[0], 0)
            self.assertLessEqual(counts[1:].max() - counts[1:].min(), 1)
            self.assertEqual(len(counts), width)
        np.testing.assert_array_equal(balanced_edits(bytes(32), [1, 1], 0), [[0, 0]])

    def test_indexed_access_does_not_use_global_random_state(self):
        args = bytes(range(32)), [25] * 4, 18
        first = balanced_edits(*args)
        self.assertFalse(np.array_equal(first, balanced_edits(args[0], args[1], 20)))
        self.assertFalse(np.array_equal(first, balanced_edits(bytes(32), args[1], 18)))
        np.testing.assert_array_equal(first, balanced_edits(*args))
        self.assertFalse(np.array_equal(first[:, 0], first[:, 1]))

    def test_bounds(self):
        for seed, widths, block in [(b'', [1], 0), (bytes(32), [], 0), (bytes(32), [1.5], 2),
                                     (bytes(32), [257], 0), (bytes(32), [0], 0),
                                     (bytes(32), [4], -1), (bytes(32), [1], 2**64)]:
            with self.assertRaises(ValueError):
                balanced_edits(seed, widths, block)
