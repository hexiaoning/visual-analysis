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


class GalleryTests(unittest.TestCase):
    def test_direct_decoding_across_menu_boundaries(self):
        from portrait_balanced_edits import BalancedGallery
        parents = np.full((3, 2, 3, 3), 100, np.uint8)
        parents[1] += 10
        boxes = [(0, 0, 1, 2), (1, 2, 2, 3)]
        menus = [[np.zeros((n, b-t, r-l, 3), np.int16)
                  for n, (t, l, b, r) in zip(pair, boxes)] for pair in [(4, 2), (1, 1)]]
        menus[0][0][1:] = np.array([-5, 9, 12])[:, None, None, None]
        menus[0][1][1] = 6
        store = BalancedGallery(bytes(32), parents, [0, 1, 0], boxes, menus, 3)
        self.assertEqual(store.address_count, 21)
        for base, start in [(2, 12), (0, 0)]:
            for block in range(3):
                for k, (x, y) in enumerate(balanced_edits(bytes(32), [4, 2], block)):
                    direct = parents[base].astype(np.int16)
                    direct[0:1, 0:2] += menus[0][0][x]
                    direct[1:2, 2:3] += menus[0][1][y]
                    np.testing.assert_array_equal(store.decode(start + 3 * block + k), direct)
        np.testing.assert_array_equal(store.decode(11), parents[1])
        for address in (-1, store.address_count, 1.5):
            with self.assertRaises(IndexError):
                store.decode(address)

    def test_reject_overlapping_boxes_and_saturation(self):
        from portrait_balanced_edits import BalancedGallery
        parent = np.zeros((1, 2, 2, 3), np.uint8)
        box = (0, 0, 1, 1)
        group = np.zeros((2, 1, 1, 3), np.int16)
        group[1] = -1
        with self.assertRaises(ValueError):
            BalancedGallery(bytes(32), parent, [0], [box, box], [[group, group]], 1)
        store = BalancedGallery(bytes(32), parent, [0], [box], [[group]], 1)
        with self.assertRaises(ArithmeticError):
            store.decode(0)
