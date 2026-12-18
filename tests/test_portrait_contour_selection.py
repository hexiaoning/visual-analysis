import unittest
from unittest.mock import patch

import numpy as np

import portrait_contour_selection as selection


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.states = np.arange(13.)[:, None]+np.zeros((1, 6))
        self.edges = ~np.eye(13, dtype=bool)
        self.row = dict(edges=self.edges, diagnostics=[dict(eligible=i < 5) for i in range(13)])

    def test_exact_three(self):
        target = self.states[[0, 2, 4]]
        self.assertEqual(set(selection.choose(self.states, self.row, target, 3)), {0, 2, 4})
        self.assertEqual(set(selection.choose(self.states, self.row, target)), {0, 2, 4})

    def test_bounds(self):
        self.edges[0, 4] = self.edges[4, 0] = False
        ids = selection.choose(self.states, self.row, self.states, 3)
        self.assertLess(max(ids), 5)
        self.assertFalse({0, 4}.issubset(ids))
        with self.assertRaises(ValueError):
            selection.choose(self.states, self.row, self.states, 5)

    def test_compromises_are_whole_faces(self):
        states = self.states.copy()
        states[0, :3] = 7.
        states[1, 3:] = 7.
        target = np.zeros((1, 6))
        self.assertEqual(selection.choose(states, self.row, target), [2])

    def test_corrupt_graph(self):
        self.edges[0, 4] = False
        with self.assertRaises(ValueError):
            selection.choose(self.states, self.row, self.states)
        self.edges[4, 0] = False
        self.states[0, 1] = np.nan
        with self.assertRaises(ValueError):
            selection.choose(self.states, self.row, self.states)

    def test_routing(self):
        with patch.object(selection.evidence.pose.aperture, 'predict', return_value=range(5)), \
             patch.object(selection.evidence, 'variants', return_value=[(i, {}) for i in range(5, 13)]), \
             patch.object(selection, 'shortlist', return_value=[6, 9]) as rank:
            out = selection.predict(None, None, None, None, {}, None, None, high_recall=True)
        self.assertTrue(rank.call_args.kwargs['high_recall'])
        self.assertEqual(out, [('contour-2', 6), ('contour-5', 9)])
