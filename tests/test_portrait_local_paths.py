import itertools
import unittest
from unittest.mock import patch

import numpy as np
import portrait_local_paths as paths


class LocalPathsTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 128, np.uint8)
        self.a = np.full((512, 512, 3), 118, np.uint8)
        self.a[::2] = 138
        self.b = self.a[::-1].copy()

    def test_shortest_path(self):
        rng = np.random.default_rng(405)
        for shape in [(1, 3), (4, 1), (4, 5)]:
            cost = rng.uniform(size=shape)
            path = paths._path(cost, .17)
            def loss(p):
                return cost[list(p), np.arange(len(p))].sum()+.17*np.abs(np.diff(p)).sum()
            options = itertools.product(range(shape[0]), repeat=shape[1])
            self.assertTrue((np.abs(np.diff(path)) <= 1).all())
            self.assertAlmostEqual(loss(path), min(loss(p) for p in options
                                                  if (np.abs(np.diff(p)) <= 1).all()))
        with self.assertRaises(ValueError):
            paths._path(np.array([[np.inf]]), 0)

    def test_seam_replay(self):
        seam = paths.boundary(self.a, self.b)
        np.testing.assert_array_equal(seam, paths.boundary(self.b, self.a))
        self.assertLess(seam[256], seam[180])
        for a, b in [(self.a, self.b), (self.b, self.a)]:
            p = paths.join(self.raw, a, b, seam)
            np.testing.assert_array_equal(p[:240], a[:240])
            np.testing.assert_array_equal(p[336:], b[336:])
            means = p.reshape(32, 16, 32, 16, 3).sum((1, 3))
            np.testing.assert_array_equal((means+128)//256, self.raw)

    def test_reject_wrong_inputs(self):
        seam = np.full(512, 270)
        seam[123] += 2
        with self.assertRaises(ValueError):
            paths.join(self.raw, self.a, self.b, seam)
        with self.assertRaises(ValueError):
            paths.supplement(self.raw+1, [(0, self.a)])
        with self.assertRaises(ValueError):
            paths.supplement(self.raw, [(1, self.a), (1, self.b)])
        with self.assertRaises(ValueError):
            paths.boundary(self.a[:, 1:], self.b)

    def test_keep_order_and_check_both_directions(self):
        pairs = [(2, self.a), (1, self.b)]
        with patch.object(paths, 'different', return_value=True):
            self.assertEqual([k for k, _ in paths.supplement(self.raw, pairs)],
                             [(2, 2), (1, 1), (2, 1), (1, 2)])
        with patch.object(paths, 'different', side_effect=[True, False]*2):
            records = paths.supplement(self.raw, pairs)
            self.assertEqual(len(records), 2)
            self.assertIs(records[0][1], self.a)
            self.assertIs(records[1][1], self.b)

    def test_screen_edge_crossing(self):
        a = np.full_like(self.a, 128)
        b = a.copy()
        b[244:340, 314:320] = 16
        seam = np.full(512, 295, np.int32)
        self.assertTrue(paths.unmatched_edge(a, b, seam))
        self.assertTrue(paths.unmatched_edge(b, a, seam))
        self.assertFalse(paths.unmatched_edge(b, b.copy(), seam))
        self.assertFalse(paths.unmatched_edge(b, np.roll(b, 2, axis=1), seam))
