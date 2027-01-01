import unittest

import numpy as np

from portrait_region_modes import compose


class RegionModesTests(unittest.TestCase):
    def test_permutations_keep_the_center(self):
        maps = np.random.default_rng(30).normal(130., 10., (5, 512, 512))
        merged, orders = compose(maps)
        np.testing.assert_allclose(merged.mean(0), maps[0], atol=.0001, rtol=0.)
        self.assertEqual(len(orders), 4)
        for row in orders:
            self.assertEqual(sorted(row), list(range(4)))

    def test_no_invented_change(self):
        maps = np.full((5, 512, 512), 77, dtype='f')
        np.testing.assert_array_equal(compose(maps)[0], maps[1:])
        maps[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            compose(maps)
