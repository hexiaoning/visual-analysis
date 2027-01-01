import unittest

import numpy as np

from portrait_gradient_hull import envelope


class GradientEnvelopeTest(unittest.TestCase):
    def test_exact_projection(self):
        x = np.array([[1., 0.], [1., 0.]])
        y = np.array([[.6, .8]])
        self.assertAlmostEqual(envelope([x], [y]), .6)
        self.assertAlmostEqual(envelope([np.eye(2)], [y]), 1.)
        self.assertAlmostEqual(envelope([x], [np.vstack([y, -y])]), 0.)

    def test_shared_offset_weights(self):
        x = [np.array([[1., 0.]])] * 2
        y = [np.eye(2), np.eye(2)[::-1]]
        self.assertAlmostEqual(envelope(x, y), .5)

    def test_dominates_all_individual_vectors(self):
        rng = np.random.default_rng(914)
        def unit(n):
            a = rng.normal(size=(n, 24))
            return a/np.linalg.norm(a, axis=1, keepdims=True)
        x = [unit(8) for _ in range(4)]
        y = [unit(9) for _ in range(4)]
        score = sum(a @ b.T for a,b in zip(x,y))/4
        best = score.min(1).max()
        bound = envelope(x, y)
        self.assertGreaterEqual(bound, best)
        self.assertLessEqual(bound, envelope(x, y, iterations=1))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            envelope([np.eye(3)], [np.eye(2)])
        with self.assertRaises(ValueError):
            envelope([np.eye(3)]*2, [np.eye(3), np.eye(3)[:2]])
