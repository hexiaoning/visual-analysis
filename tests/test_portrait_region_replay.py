import unittest

import numpy as np

from portrait_region_replay import best_code, blend, regional_cost, weights


class LocalReplayTests(unittest.TestCase):
    def test_neutrality(self):
        pair = np.random.default_rng(123).integers(0, 255, (2, 512, 512, 3), dtype='uint8')
        masks = weights()
        for code in (1, 4, 13):
            pic = blend(pair, masks, code)
            other = blend(pair[::-1], masks, 15-code)
            np.testing.assert_allclose(pic.astype(float), other, atol=1.)
            np.testing.assert_array_equal(blend(pair[[0, 0]], masks, code), pair[0])

    def test_local_preference(self):
        pair = np.random.default_rng(1).integers(0, 255, (2, 512, 512, 3), dtype='uint8')
        obs = blend(pair, weights(), 9)
        self.assertEqual(best_code(regional_cost(pair, obs)), 9)
        with self.assertRaises(ValueError):
            best_code(np.full((2, 4), np.nan))
        with self.assertRaises(ValueError):
            blend(pair, weights(), 16)
