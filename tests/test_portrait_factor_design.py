from itertools import combinations, product
from unittest import TestCase

from portrait_factor_design import pairwise_addresses


class PairwiseAddressTest(TestCase):
    def test_projects_to_complete_mixed_radices(self):
        for radices in ((1,), (7,), (1, 2, 3, 5, 7), (18,) * 16 + (16,), (2,) * 9):
            with self.subTest(radices=radices):
                rows = list(pairwise_addresses(radices))
                self.assertEqual(len(set(rows)), len(rows))
                for axis, levels in enumerate(radices):
                    self.assertEqual({row[axis] for row in rows}, set(range(levels)))
                for left, right in combinations(range(len(radices)), 2):
                    expected = set(product(range(radices[left]), range(radices[right])))
                    self.assertEqual({(row[left], row[right]) for row in rows}, expected)

    def test_empty_or_invalid_axes_are_rejected(self):
        for radices in ((), (0, 4), (4, 2.0), (True, 3)):
            with self.subTest(radices=radices), self.assertRaises(ValueError):
                list(pairwise_addresses(radices))
