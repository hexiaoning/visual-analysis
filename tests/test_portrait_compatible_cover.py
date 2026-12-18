import unittest
from itertools import combinations
from unittest.mock import patch

import numpy as np

import portrait_compatible_cover as cover


def graph(edges, eligible):
    return dict(edges=edges, diagnostics=[dict(eligible=v) for v in eligible])


class CompatibleTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(715)

    def test_exact_against_brute_force(self):
        for n in range(1, 10):
            for threshold in (.05, .50, .95):
                edges = np.triu(self.rng.random((n, n)) < threshold, 1)
                edges |= edges.T.copy()
                good = self.rng.random(n) > .25
                good[0] = True
                problem = graph(edges, good)
                universe = set(np.flatnonzero(good))
                sets = [ids for size in range(1, n+1) for ids in combinations(sorted(universe), size)
                        if all(edges[i, j] for i, j in combinations(ids, 2))]
                expected = {ids for ids in sets if not any(
                    all(edges[k, j] for j in ids) for k in universe-set(ids))}
                maximal = list(cover.maximal(problem))
                self.assertEqual(set(maximal), expected)
                self.assertEqual(len(maximal), len(expected))
                states = self.rng.normal(size=(n, 9))
                goals = self.rng.normal(size=(12, 9))
                costs = cover.distance(states, goals)
                best = min(cover.risk(costs[list(ids)].min(0)) for ids in sets)
                result = cover.select(states, goals, problem)
                self.assertAlmostEqual(result['risk'], best)
                self.assertIn(tuple(sorted(result['ids'])), expected)

    def test_avoids_first_conflict(self):
        x = np.array([np.zeros(9), np.ones(9), -np.ones(9)])
        g = graph(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], bool), [True]*3)
        self.assertEqual(set(cover.select(x, x[1:], g)['ids']), {1, 2})

    def test_uses_risk_not_count(self):
        g = graph(np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], bool), [True]*3)
        x = np.array([np.zeros(9), np.ones(9), -np.ones(9)])
        self.assertEqual(cover.select(x, x[:1], g)['ids'], [0])

    def test_bad_graph(self):
        with self.assertRaises(ValueError):
            list(cover.maximal(graph(np.ones((3, 3), bool), [True]*3)))
        with self.assertRaises(ValueError):
            list(cover.maximal(graph(np.zeros((2, 2), bool), [False]*2)))
        with self.assertRaises(ValueError):
            cover.distance(np.full((1, 9), np.nan), np.zeros((1, 9)))

    def test_calibration_and_repeatability(self):
        x = self.rng.normal(size=(23, 21, 9))
        y = self.rng.normal(size=(23, 9))
        history = self.rng.normal(size=(84, 6))
        m = cover.calibrate(x, y)
        s = cover.support(x[0], m, history)
        self.assertEqual(s.shape, (340, 9))
        np.testing.assert_array_equal(s, cover.support(x[0], m, history))
        np.testing.assert_allclose(s[-1], x[0, :5].mean(0))
        with self.assertRaises(ValueError):
            cover.calibrate(x[:10], y[:10])

    def test_seams_saturated_and_arbitrary(self):
        for lo, hi in [(0, 256), (0, 2), (254, 256)]:
            anchor = self.rng.integers(lo, hi, (512, 512, 3), dtype='u1')
            raw = cover.CAMERA.forward(anchor)
            # Flip the rows of each camera block to preserve observations.
            other = anchor.reshape(32, 16, 512, 3)[:, ::-1].reshape(anchor.shape)
            q = cover.smooth(raw, anchor, other)
            np.testing.assert_array_equal(cover.CAMERA.forward(q), raw)
            mask = np.ones(q.shape[:2], bool)
            mask[147:397, 147:365] = False
            np.testing.assert_array_equal(q[mask], anchor[mask])
            np.testing.assert_array_equal(cover.smooth(raw, anchor, anchor), anchor)

    def test_invalid_block_means(self):
        anchor = np.zeros((512, 512, 3), dtype='u1')
        raw = cover.CAMERA.forward(anchor)
        with self.assertRaises(ValueError):
            cover.smooth(raw, anchor, anchor+1)

    def test_public_route(self):
        c = cover.sampler.contour
        with patch.object(c.pose.aperture, 'predict', return_value=range(5)), \
             patch.object(c, 'variants', return_value=[(i, {}) for i in range(5, 13)]), \
             patch.object(cover.pose.stats, 'locate', return_value=None), \
             patch.object(cover.sampler, 'search', return_value=(list(range(21)), {})), \
             patch.object(cover, 'complete', return_value=(range(29), dict(choice=dict(ids=[21, 25])))):
            result = cover.predict(None, None, None, None, {'residual': None}, None, None, None, None)
        self.assertEqual(result, [('gap-1', 21), ('gap-5', 25)])
