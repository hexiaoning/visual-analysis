import unittest

import numpy as np

from portrait_visible_expansion import expand


def graph():
    edges = ~np.eye(13, dtype=bool)
    return dict(ids=list(range(5)), edges=edges, distances=edges.astype(float),
                diagnostics=[dict(eligible=i < 9) for i in range(13)])


class VisibleExpansionTests(unittest.TestCase):
    def test_more_than_five_only_if_pairwise_distinct(self):
        g = graph()
        for a, b in [(5, 6), (5, 7), (3, 8)]:
            g['edges'][a, b] = g['edges'][b, a] = False
        self.assertEqual(expand(g), [0, 1, 2, 3, 4, 6, 7])
        self.assertEqual(g['ids'], list(range(5)))
        self.assertEqual(expand(dict(g, ids=expand(g))), expand(g))

    def test_rejects_invalid_shortlist(self):
        g = graph()
        g['edges'][0, 1] = False
        with self.assertRaises(ValueError):
            expand(g)
        g['edges'][1, 0] = False
        with self.assertRaises(ValueError):
            expand(g)

    def test_near_duplicates_do_not_fill_quota(self):
        g = graph()
        g['edges'][1, 5:] = g['edges'][5:, 1] = False
        self.assertEqual(expand(g), g['ids'])
