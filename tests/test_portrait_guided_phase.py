import unittest

import numpy as np
from portrait_guided_phase import combine, edge_strength, follow, replay, select_edges


class GuidedPhaseTest(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 70, dtype=np.uint8)
        self.x[:, 256:] = 200

    def test_identity(self):
        np.testing.assert_array_equal(combine(self.x, self.x), self.x)
        np.testing.assert_array_equal(follow(self.x, self.x), self.x)
        view, sigma, error = replay(self.x, self.x)
        self.assertEqual((sigma, error), (0., 0.))
        np.testing.assert_array_equal(view, self.x)

    def test_separate_edge(self):
        self.assertGreater(edge_strength(self.x), edge_strength(self.x*0))
        with self.assertRaises(ValueError):
            combine(self.x, self.x, strength=1.2)

    def test_rank(self):
        scores = [.97, .98, .89, .55]
        detail = [5., 4., 4.8, 30.]
        self.assertEqual(select_edges(detail, scores, lambda a, b: True)[0], [0, 2])
        self.assertEqual(select_edges(detail, scores, lambda a, b: False)[0], [0])
        self.assertEqual(select_edges([0.], [.99], lambda a, b: True)[0], [])
        with self.assertRaises(ValueError):
            select_edges([1.], [float('nan')], None)
