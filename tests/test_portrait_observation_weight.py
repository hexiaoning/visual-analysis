import unittest
import numpy as np
import portrait_observation_weight as weight


class ObservationWeightTest(unittest.TestCase):
    def setUp(self):
        self.x = np.full((32, 32, 3), 120, np.uint8)
        rng = np.random.default_rng(7050)
        self.bank = rng.integers(0, 255, (48, 128, 128), np.uint8), np.ones((48, 12))

    def test_unpenalized_intercept(self):
        x, coef, precision = weight.fit(self.bank)
        np.testing.assert_allclose(coef[-1], 1.)
        np.testing.assert_allclose(coef[:-1], 0., atol=1.e-12)
        self.assertGreater(np.linalg.eigvalsh(precision).min(), 0.)

    def test_visibility_and_budget(self):
        edges = np.ones((13, 13), bool)
        edges[1, 2] = edges[2, 1] = False
        graph = dict(edges=edges, old=[1, 3], distances=1.-np.eye(13),
                     diagnostics=[dict(eligible=i != 0) for i in range(13)])
        stats = np.tile(np.arange(13)[:, None], (1, 9))
        result = weight.choose(self.x, stats, graph, weight.fit(self.bank))
        self.assertEqual(result['ids'], [1, 3])
        self.assertAlmostEqual(result['penalties'][1], 0.)
        with self.assertRaises(ValueError):
            weight.choose(self.x, stats[:-1], graph, weight.fit(self.bank))

    def test_reject_invalid_labels(self):
        with self.assertRaises(ValueError):
            weight.fit((self.bank[0], self.bank[1]*np.nan))
