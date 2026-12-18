import unittest
from itertools import combinations

import numpy as np

import portrait_anchored_exchange as ex


def record(n, ids, *, pairs=None, invalid=()):
    pairs = combinations(range(n), 2) if pairs is None else pairs
    edges = np.zeros((n, n), bool)
    for i, j in pairs:
        edges[i, j] = edges[j, i] = True
    return dict(edges=edges.tolist(), ids=ids,
                diagnostics=[dict(eligible=i not in invalid) for i in range(n)])


class Anchors(unittest.TestCase):
    def setUp(self):
        self.samples = np.zeros((12, 6))

    def test_two_at_once_and_direction(self):
        # The first two conflict with both better candidates.
        x = np.repeat(np.array([[.80], [1.2], [.99], [1.01]]), 6, axis=1)
        r = record(4, [0, 1], pairs=[(0, 1), (2, 3)])
        z = ex.solve(x, r, self.samples)
        self.assertEqual(z['ids'], [2, 3])
        self.assertEqual(z['witness'], [2, 3])
        self.assertLess(z['loss'], z['initial'])
        self.assertEqual(len(z['trace']), 1)
        self.assertEqual(r['ids'], [0, 1])

    def test_distant_improvement_rejected(self):
        x = np.array([[1.]*6, [1.27]*6, [1.3]*6])
        r = record(3, [0])
        self.assertEqual(ex.solve(x, r, self.samples)['ids'], [0])
        self.assertEqual(ex.solve(x, r, self.samples, broad=True)['ids'], [1])

    def test_never_chain_beyond_original(self):
        x = np.repeat(np.arange(0, 1.1, .1)[:, None], 6, axis=1)
        z = ex.solve(x, record(len(x), [0]), self.samples)
        self.assertEqual(z['ids'], [2])
        self.assertEqual(z['prior'], [0])

    def test_multiple_batches_no_invalid(self):
        x = np.tile(np.linspace(.6, 1., 85)[:, None], 6)
        z = ex.solve(x, record(len(x), [0], invalid=(42,)), self.samples)
        self.assertGreater(z['count'], 32)
        self.assertNotIn(42, z['ids'])

    def test_no_duplicate_for_tie(self):
        x = np.ones((6, 6))
        z = ex.solve(x, record(6, [3, 2, 0]), self.samples)
        self.assertEqual(z['ids'], [3, 2, 0])
        self.assertEqual(z['trace'], [])
        self.assertEqual(z['loss'], 0.)

    def test_bound_and_replay(self):
        rng = np.random.default_rng(811)
        for broad in (False, True):
            x = 1.+rng.normal(size=(25, 6))*.24
            refs = rng.normal(size=(90, 6))
            old = [6, 1, 4, 0]
            r = record(len(x), old, invalid=(9, 10))
            z = ex.solve(x, r, rng.normal(size=(27, 6)), broad=broad)
            ids = set(old)
            last = z['initial']
            for step in z['trace']:
                self.assertLess(step['loss'], last)
                last = step['loss']
                self.assertEqual(len(step['removed']), len(step['added']))
                ids.difference_update(step['removed'])
                ids.update(step['added'])
                self.assertEqual(len(ids), len(old))
                self.assertFalse({9, 10} & ids)
                self.assertLessEqual(ex._distances(x[old], x[list(ids)]).min(1).max(), z['radius'])
            self.assertEqual(ids, set(z['ids']))
            self.assertEqual(last, z['loss'])
            gap = ex._distances(x[list(ids)], refs).min(0)-ex._distances(x[old], refs).min(0)
            self.assertLessEqual(gap.max(), max(z['distances'])+1.e-10)

    def test_calibration(self):
        a = np.random.default_rng(33).normal(size=(27, 6))
        t, w = ex._targets(np.zeros(6), a)
        self.assertTrue(np.all(t[:, [0, 4]] >= 0))
        self.assertEqual(t.shape, (27*27*2+27*5, 6))
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertTrue(np.all(w > 0))
        for bad in (a[:11], a[:, :-1], a*np.nan, [1]*6):
            with self.assertRaises(ValueError):
                ex._targets(np.zeros(6), bad)

    def test_invalid_graph(self):
        x = np.ones((3, 6))
        for bad in (record(3, []), record(3, [0, 0]), record(3, [0, 1], pairs=[]),
                    record(3, [2], invalid=(2,)), record(3, [True]), record(2, [0])):
            with self.assertRaises(ValueError):
                ex.solve(x, bad, self.samples)
        with self.assertRaises(ValueError):
            ex.solve(x*np.nan, record(3, [0]), self.samples)
