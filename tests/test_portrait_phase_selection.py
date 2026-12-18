import unittest
from itertools import combinations
import cv2
import numpy as np

import portrait_phase_dictionary as phase
import portrait_phase_registration as aligned
import portrait_phase_selection as chooser


def graph(edges, eligible):
    return dict(edges=edges, diagnostics=[dict(eligible=j) for j in eligible])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(717)

    def test_exact_on_rectangular_problems(self):
        for n in range(1, 11):
            for p in (.02, .4, .75, 1.):
                edges = np.triu(self.rng.random((n, n)) < p, 1)
                edges |= edges.T.copy()
                good = self.rng.random(n) > .3
                good[0] = True
                cost = self.rng.integers(0, 7, (n, 14)).astype(float)
                sets = [list(s) for k in range(1, n+1) for s in combinations(np.flatnonzero(good), k)
                        if all(edges[i, j] for i, j in combinations(s, 2))]
                optimum = min(cost[s].min(0).max() for s in sets)
                answer = chooser.solve(cost, graph(edges, good))
                self.assertEqual(answer['radius'], optimum)
                self.assertIn(sorted(answer['ids']), sets)
                self.assertEqual(cost[answer['ids'], answer['witness']].min(), optimum)

    def test_ineligible_can_be_target_not_source(self):
        costs = np.array([[0., 2., 4.], [2., 0., 2.], [4., 2., 0.]])
        g = graph(np.zeros((3, 3), bool), [True, False, True])
        result = chooser.solve(costs, g)
        self.assertEqual(result['radius'], 4.)
        self.assertNotIn(1, result['ids'])

    def test_capacity_and_duplicate_costs(self):
        for n in (37, 49, 64):
            result = chooser.solve(np.zeros((n, n)), graph(~np.eye(n, dtype=bool), [True]*n))
            self.assertEqual(result['ids'], list(range(n)))

    def test_invalid_costs(self):
        g = graph(np.zeros((4, 4), bool), [True]*4)
        for arr in [np.full((4, 1), np.inf), -np.ones((4, 3)), np.ones((4, 0)), np.ones((3, 4))]:
            with self.assertRaises(ValueError):
                chooser.solve(arr, g)
        with self.assertRaises(ValueError):
            chooser.solve(np.zeros((4, 4)), graph(np.eye(4, dtype=bool), [True]*4))

    def test_displaced_window_means_in_both_orientations(self):
        tiles = self.rng.integers(0, 256, (2, 112, 256), dtype='u1')
        data = phase._windows(tiles)
        for j in (0, 8, 24, 48, 49, 67, 97):
            dy, dx = divmod(j % 49, 7)
            y, x = 16+phase.OFFSETS[dy], 16+phase.OFFSETS[dx]
            source = tiles[0] if j < 49 else tiles[0, :, ::-1]
            expected = source[y:y+80, x:x+224].reshape(5, 16, 14, 16).mean((1, 3))
            np.testing.assert_array_equal(expected, data[0, j])

    def test_single_vote_and_deterministic_fields(self):
        crops = self.rng.integers(0, 256, (25, 240, 256), dtype='u1')
        prior = phase.Dictionary(crops)
        q = self.rng.uniform(0., 255., (32, 32)).astype('f')
        for j in (0, 1):
            data = prior.nearest(q, j)
            self.assertEqual(len(set(data[4])), 24)
            a, b, log = prior.fields(q, j)
            c, d, again = prior.fields(q, j)
            self.assertEqual(log, again)
            self.assertEqual(len({x['sample'] for x in log}), 8)
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)

    def test_flat_dark_and_light_do_not_acquire_features(self):
        for v in (0., 3., 255.):
            src = np.full((80, 224), v, 'f')
            delta, support = aligned._align(src, self.rng.normal(size=src.shape).astype('f'))
            self.assertEqual(support, 0.)
            np.testing.assert_array_equal(delta, np.zeros_like(src))

    def test_registration_replay_and_exterior(self):
        p = self.rng.integers(30, 200, (512, 512, 3), dtype='u1')
        low = phase.CAMERA.forward(p)
        parts, outside = [], np.ones(p.shape[:2], bool)
        for l, r, t, b in phase.REGIONS:
            pic = p[16*t:16*b, 16*l:16*r]
            band = phase._band(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f'), 5.5)
            parts.append((band, np.stack([np.roll(band, 1, axis=1)]), []))
            outside[16*t+5:16*b-5, 16*l+5:16*r-5] = False
        result, w = aligned.render(low, p, parts, [0, 0])
        np.testing.assert_array_equal(result[outside], p[outside])
        np.testing.assert_array_equal(phase.CAMERA.forward(result), low)
        self.assertTrue((result != p).any())
        self.assertTrue(min(w) > .05)
        with self.assertRaises(ValueError):
            aligned.render(low, p, parts, [0, 4])

    def test_dictionary_validation(self):
        for a in [np.zeros((24, 240, 256)), np.zeros((2, 240, 256), 'u1')]:
            with self.assertRaises(ValueError):
                phase.Dictionary(a)

    def test_protected_output_never_replaced(self):
        edges = ~np.eye(7, dtype=bool)
        edges[2, 0] = edges[0, 2] = False
        edges[3, 4] = edges[4, 3] = False
        g = graph(edges, [True]*6+[False])
        d = np.ones((7, 7))
        d[2] = 0.
        d[4] *= .3
        chosen = chooser.retain(d, g, [1, 0], 2)['ids']
        self.assertEqual(chosen, [1, 0, 4, 5])
        loss = self.rng.random((7, 100))
        self.assertTrue(np.all(loss[chosen].min(0) <= loss[[1, 0]].min(0)))
        for invalid in ([0, 0], [0, 2], [-1], []):
            with self.assertRaises(ValueError):
                chooser.retain(d, g, invalid, 2)

    def test_no_safe_additions(self):
        g = graph(np.zeros((8, 8), bool), [True]*8)
        self.assertEqual(chooser.retain(np.eye(8), g, [1], 3)['ids'], [1])
