import itertools
import unittest

import numpy as np

from portrait_regional_corners import regional_corners
from portrait_signed_portfolio import signed_stream


class RegionalCornerTest(unittest.TestCase):
    def setUp(self):
        self.basis = np.random.default_rng(19).integers(-4, 5, (6, 8, 8, 3), dtype=np.int8)
        self.mask = np.eye(8)

    def test_matches_exhaustive_energy_and_both_signs(self):
        checked = list(regional_corners(self.basis, {"mask": self.mask}, count=3))
        self.assertEqual(len(checked), 6)
        all_codes = list(itertools.product((-1, 1), repeat=len(self.basis)))

        def energy(code):
            values = np.tensordot(np.int64(code), self.basis, axes=1)
            return int(((values * self.mask[..., None]) ** 2).sum())
        expected = sorted([energy(c) for c in all_codes], reverse=True)[:6]
        self.assertEqual(expected, [v for _, _, v in checked])
        for i, (_, code, value) in enumerate(checked):
            np.testing.assert_array_equal(code, -checked[i ^ 1][1])
            self.assertEqual(energy(code), value)

    def test_duplicate_regions_and_dimension_bound(self):
        masks = {"x": self.mask, "y": self.mask}
        self.assertEqual(len(list(regional_corners(self.basis, masks))), 8)
        with self.assertRaises(ValueError):
            list(regional_corners(np.tile(self.basis, (3, 1, 1, 1)), masks))
        with self.assertRaises(ValueError):
            list(regional_corners(self.basis, {"bad": 2 * self.mask}))

    def test_extension_preserves_stream_and_rechecks_new_pixels(self):
        center = np.full((8, 8, 3), 120, dtype=np.uint8)
        def accept(pic):
            return True if pic[0, 0, 0] >= 120 else None
        args = (center, self.basis, {"test": self.mask}, accept, 8)
        plain = list(signed_stream(*args))
        full = list(signed_stream(*args, regional_pairs=4))
        self.assertGreater(len(full), len(plain))
        codes = [p.tobytes() for _, _, p, _ in full]
        self.assertEqual(codes[:len(plain)], [p.tobytes() for _, _, p, _ in plain])
        self.assertEqual(len(codes), len(set(codes)))
        self.assertTrue(all(accept(p) for _, _, p, _ in full))
