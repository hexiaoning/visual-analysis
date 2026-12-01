import unittest

import numpy as np

from portrait_visibility_cover import select_visibility_candidates


class PortraitVisibilityCoverTests(unittest.TestCase):
    def test_keeps_alternative_from_beyond_the_default_search_window(self):
        errors = np.column_stack((np.arange(200), np.r_[10 + np.arange(199), 0]))
        choices, order, values = select_visibility_candidates(errors, [[1, 0], [0, 1]], [1, 1], 2)
        np.testing.assert_array_equal(choices, [0, 199])
        np.testing.assert_array_equal(order[0], [0, 199])
        self.assertLess(values[0], values[1])
        self.assertEqual(values[1], 1.)

    def test_ranking_is_independent_of_magnitude_of_one_regions_units(self):
        errors = np.array([[8., 2., 1.], [11., 1., 5.], [5., 3., 3.], [7., 5., 6.]])
        profiles = [[2., 3., 1.], [0., 0., 3.]]
        first = select_visibility_candidates(errors, profiles, [.7, .3], 3)
        scaled = select_visibility_candidates(errors * [1., 30., .05], profiles, [.7, .3], 3)
        for left, right in zip(first, scaled, strict=True):
            np.testing.assert_array_equal(left, right)
