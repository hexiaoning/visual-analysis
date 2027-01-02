import unittest
import numpy as np
from portrait_relative_pair_1092 import bands, signature, score, train


class RelativePair(unittest.TestCase):
    def test_symmetry_and_grayscale(self):
        rng = np.random.default_rng(1092)
        obs, a, b = [bands(rng.integers(256, size=(512, 512), dtype='uint8')) for _ in range(3)]
        np.testing.assert_allclose(signature(obs, a, b), signature(obs, b, a))
        self.assertTrue(np.isfinite(signature(obs, a, a)).all())
        with self.assertRaises(ValueError):
            bands(np.zeros((1, 1), 'uint8'))

    def test_invariance(self):
        x = np.random.default_rng(92).normal(size=(8, 32))
        model = train(x, [0, 1]*4, np.repeat(range(4), 2))
        self.assertAlmostEqual(score(x, model)[1], score(x[1], model))
        with self.assertRaises(ValueError):
            train(x, [0, 1]*4, range(8))
        with self.assertRaises(ValueError):
            score(x, np.zeros_like(model))