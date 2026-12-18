import unittest

import numpy as np
from portrait_eye_strain import protect, strain


class EyeStrainTest(unittest.TestCase):
    def test_units_and_symmetric_controls(self):
        self.assertAlmostEqual(strain(20, [1]*6), 3/22.4)
        self.assertAlmostEqual(strain(0, [-1]*6), -.3)
        with self.assertRaises(ValueError):
            strain(15, [np.inf]*6)

    def test_protects_anchor_does_not_mutate_graph(self):
        edges = np.ones((13, 13), bool)
        np.fill_diagonal(edges, False)
        edges[0, 7] = edges[7, 0] = False
        graph = dict(old=[0, 4], edges=edges, distances=1.-np.eye(13),
                     diagnostics=[dict(eligible=True) for _ in range(13)])
        plans = [dict(motion=[x]*6) for x in (2., -2., .1, -.1, .1, .1, .1, .1)]
        out = protect(graph, 15., plans)
        self.assertEqual(out['blocked'], [5, 6])
        self.assertEqual(out['ids'], [0, 4, 8, 9, 10])
        self.assertTrue(all(d['eligible'] for d in graph['diagnostics']))
        self.assertEqual(protect(graph, 15., plans, max_ratio=1.)['ids'], graph['old'])
        with self.assertRaises(ValueError):
            protect(graph, 15., plans[:3])
