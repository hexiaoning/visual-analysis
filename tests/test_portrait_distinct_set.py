import unittest
from portrait_distinct_set import select


class DistinctSetTest(unittest.TestCase):
    def test_nontransitive_duplicates(self):
        self.assertEqual(select([.5, .9, .6], {(0, 2): .3}), (0, 2))

    def test_three_beats_farthest_pair(self):
        pairs = {(0, 1): 2., (1, 2): .2, (1, 3): .3, (2, 3): .1}
        self.assertEqual(select([.7]*4, pairs), (1, 2, 3))

    def test_agreement_then_distance(self):
        pairs = {(0, 1): .8, (0, 2): .7}
        self.assertEqual(select([.1, .3, .4], pairs), (0, 2))
        self.assertEqual(select([0.]*3, pairs), (0, 1))

    def test_no_distinct_pair(self):
        self.assertEqual(select([.2, .7, .7], {}), (1,))

    def test_bad_inputs(self):
        for scores, pairs in [([], {}), ([.1]*17, {}), ([float("nan")], {}),
                              ([.5], {(0, 1): .2}), ([0., 0.], {(1, 0): .2}),
                              ([.1, .2], {(0, 1): float("inf")})]:
            with self.assertRaises(ValueError):
                select(scores, pairs)

    def test_anchor_retained_even_if_smaller(self):
        pairs = {(0, 1): 2., (1, 2): .2, (1, 3): .3, (2, 3): .1}
        self.assertEqual(select([.7]*4, pairs, anchor=0), (0, 1))
        self.assertEqual(select([.9, .2], {}, anchor=1), (1,))

    def test_invalid_anchor(self):
        for index in (-1, 2, True, 1.):
            with self.assertRaises(ValueError):
                select([.1, .5], {}, anchor=index)
