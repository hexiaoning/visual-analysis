from itertools import product
from unittest import TestCase

import numpy as np
from portrait_stratified_portfolio import directional_addresses, diversity_order, stratified_order


class PortraitStratifiedPortfolioTest(TestCase):
    def test_stratification_preserves_small_groups_and_all_addresses(self):
        points = np.array([[0], [2], [4], [200], [202], [100]])
        self.assertEqual(diversity_order(points[:3]), (1, 0, 2))
        self.assertEqual(stratified_order(points, ["a", "a", "a", "b", "b", "c"]),
                         (1, 3, 5, 0, 4, 2))
        self.assertEqual(diversity_order(np.zeros((4, 2))), (0, 1, 2, 3))

    def test_directional_addresses_match_exhaustive_integer_extrema(self):
        options = [np.array([[0, 1], [3, -10], [1, 1]]),
                   np.array([[0, 3, -4], [7, 3, 4], [0, 0, 0]]),
                   np.array([[2, 2], [-9, 0], [5, 6]])]
        lengths = [item.shape[1] for item in options]
        scores = np.stack([sum(option[:, d] for option, d in zip(options, digits, strict=True))
                           for digits in product(*(range(n) for n in lengths))])
        extreme = directional_addresses(lengths, options)
        np.testing.assert_array_equal(extreme, [scores.argmin(axis=0), scores.argmax(axis=0)])

    def test_rejects_mixed_radix_overflow(self):
        with self.assertRaisesRegex(ValueError, "exceeds int64"):
            directional_addresses([2] * 64, [np.array([[0, 1]])] * 64)
