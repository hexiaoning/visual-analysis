import unittest
import numpy as np
from portrait_anchor_regret_1099 import features, fit, select


class AnchorTest(unittest.TestCase):
    def setUp(self):
        self.sim = np.ones(25)
        self.b = dict(rows=[dict(eye=.9, train=.9, edge=1., detector=.55)
                            for _ in range(25)], eligible=list(range(25)), links=[])

    def test_empty(self):
        self.b["eligible"] = []
        self.assertEqual(select(self.b, self.sim), [])

    def test_preserve_single(self):
        self.b["links"] = [(1, 2), (1, 3), (2, 3)]
        self.assertEqual(select(self.b, self.sim), [0])

    def test_clique(self):
        self.b["links"] = [(0, 1), (0, 2), (1, 2), (0, 3)]
        self.assertEqual(select(self.b, self.sim), [0, 1, 2])

    def test_reject_weak(self):
        self.b["links"] = [(0, 1)]
        self.sim[1] = .3
        self.assertEqual(select(self.b, self.sim), [0])

    def test_training(self):
        y = np.zeros(25)
        y[9:13] = 1.
        w = fit([(self.b, self.sim, y)])
        self.assertEqual(select(self.b, self.sim, w), [9])
        np.testing.assert_allclose(fit([(self.b, self.sim, y*0)]), 0.)

    def test_eligible_only(self):
        self.b["eligible"] = [7, 3]
        before = features(self.b, self.sim)
        self.sim[0] = .01
        np.testing.assert_array_equal(before, features(self.b, self.sim))
        self.assertEqual(select(self.b, self.sim), [7])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            select(self.b, self.sim, np.zeros(16))
        with self.assertRaises(ValueError):
            fit([(self.b, self.sim, -self.sim)])
        with self.assertRaises(ValueError):
            features(self.b, self.sim[:-1])