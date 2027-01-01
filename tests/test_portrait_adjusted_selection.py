import unittest

import numpy as np

from portrait_adjusted_selection import local_extremes, select_adjusted


class AdjustedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.obs = np.random.default_rng(9).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.support = np.ones((512, 512), 'f')

    def test_no_duplicate_and_no_position_bias(self):
        views = [self.obs, self.obs, self.obs, self.obs, self.obs, self.obs]
        for idx in range(1, 5):
            test = list(views)
            for k in range(1, 5):
                if k != idx:
                    test[k] = 255-self.obs
            pick, _ = select_adjusted(test, self.support)
            self.assertEqual(pick, [idx])
        pick, _ = select_adjusted(views, self.support*0)
        self.assertEqual(pick, [])

    def test_center_fallback(self):
        pick, _ = select_adjusted([self.obs]+[255-self.obs]*4+[self.obs], self.support)
        self.assertEqual(pick, [0])
        with self.assertRaises(ValueError):
            select_adjusted([self.obs]*5, self.support)

    def test_zero_and_bounded_extremes(self):
        maps = np.full((4, 512, 512), 101., dtype='f')
        np.testing.assert_array_equal(local_extremes(maps), maps[:2])
        maps[0, 190:250, 112:265] = 201.
        a, b = local_extremes(maps)
        np.testing.assert_allclose((a+b)*.5, maps.mean(0), atol=.0001)
        self.assertGreater(float(np.max(abs(a-b))), 1.)
        self.assertLessEqual(float(np.max(abs(a-b))), 76.001)
        maps[0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            local_extremes(maps)
