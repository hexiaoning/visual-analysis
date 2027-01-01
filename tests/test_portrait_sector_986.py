import unittest

import numpy as np

from portrait_sector_986 import undo_rotation


class TestUndo(unittest.TestCase):
    def test_head_and_pixel_locations(self):
        x = np.arange(5*3*4).reshape(5, 3, 4)
        for k, order in enumerate(([0, 1, 2, 3, 4], [0, 2, 3, 4, 1],
                                   [0, 3, 4, 1, 2], [0, 4, 1, 2, 3])):
            z = np.rot90(x[order], k, axes=(1, 2))
            np.testing.assert_array_equal(undo_rotation(z, k), x)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            undo_rotation(np.ones((4, 12, 12)), 0)
        with self.assertRaises(ValueError):
            undo_rotation(np.ones((5, 12, 12)), 4)


class TestContrast(unittest.TestCase):
    def test_opposites_and_stationary(self):
        from portrait_audit_sector_986 import contrast
        paths = np.array([[[6, 0], [0, 5], [-6, 0], [0, -5]]], float)
        scores = np.eye(4)[None]
        delta, valid = contrast(paths, scores)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(delta, 1.)
        np.testing.assert_array_equal(contrast(-paths, scores)[0], -1.)
        self.assertFalse(contrast(paths*.1, scores)[1].any())


class TestContour(unittest.TestCase):
    def test_antisymmetry_and_cap(self):
        from portrait_sector_986 import contour_pair
        center = np.full((512, 512, 3), 128, np.uint8)
        for wide, cap in [(False, 22), (True, 32)]:
            a = contour_pair(center, center+60, center-60, wide=wide)
            b = contour_pair(center, center-60, center+60, wide=wide)
            np.testing.assert_array_equal(a, b[::-1])
            self.assertEqual(int(a.max()), 128+cap)
            self.assertEqual(int(a.min()), 128-cap)

    def test_equal_sectors_return_one(self):
        from portrait_sector_986 import contour_selection
        bank = np.random.default_rng(7).integers(0, 256, (1, 512, 512, 3), dtype=np.uint8)
        _, meta = contour_selection(np.repeat(bank, 6, axis=0))
        self.assertEqual(meta["ids"], [1])