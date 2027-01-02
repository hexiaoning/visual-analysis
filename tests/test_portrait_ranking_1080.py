import unittest

import numpy as np

from portrait_ranking_1080 import design, fit, rank


class Ranking(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(clear=True, detector=.5, eye=.9, train=.95, edge=1.)
                     for _ in range(14)]

    def test_gate_and_diversity(self):
        self.rows[0]["clear"] = False
        self.rows[1]["detector"] = .1
        self.rows[2]["train"] = .54
        self.rows[3]["eye"] = .54
        eligible = design(self.rows)[1]
        self.assertEqual(np.flatnonzero(eligible).tolist(), list(range(4, 14)))
        screen = dict(rows=self.rows, links=[[0, 5], [1, 5], [4, 6]])
        self.assertEqual(rank(screen, np.zeros(16)), [4, 6])

    def test_within_frame_contrast(self):
        y = np.arange(14) % 3
        w = fit([(self.rows, y), (self.rows, y+1)])
        np.testing.assert_allclose(w, fit([(self.rows, y+2)]*2), atol=1.e-7)
        self.assertGreater(np.linalg.norm(w), 0.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            design(self.rows[:10])
        with self.assertRaises(ValueError):
            fit([(self.rows, np.zeros(14))])
        with self.assertRaises(ValueError):
            fit([(self.rows, np.ones(14)*5)]*2)
        self.rows[2]["eye"] = np.nan
        with self.assertRaises(ValueError):
            design(self.rows)