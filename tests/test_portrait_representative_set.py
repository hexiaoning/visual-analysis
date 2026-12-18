import itertools
import os
import unittest

import numpy as np

from portrait_representative_set import Selector


def fixture(rng, n):
    edges = np.triu(rng.random((n, n)) < .62, 1)
    flag = rng.random(n) < .86
    flag[0] = True
    return rng.normal(size=(n, 6)), dict(edges=edges | edges.T,
                                        diagnostics=[dict(eligible=bool(b)) for b in flag])


def objective(x, offsets):
    y = np.concatenate([x[:5].mean(0)+offsets, x])
    return np.sqrt(np.mean((x[:, None]-y)**2, 2))


def rank(ids, d, good, split):
    margins = d[list(ids)].min(0)
    mean = .6*margins[:split].mean()+.4*margins[split:].mean()
    worst = (margins-d[good].min(0)).max()
    return mean, worst, -len(ids), sum(1 << j for j in ids)


@unittest.skipUnless(os.environ.get('PORTRAIT_SELECTOR_DLL'), 'Build the selection adapter first')
class Native(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(719)
        self.offsets = self.rng.normal(size=(11, 6))
        self.dll = os.environ['PORTRAIT_SELECTOR_DLL']
        self.engine = Selector(self.dll, self.offsets)

    def test_complete_against_brute_force(self):
        for n in range(5, 12):
            for _ in range(12):
                x, g = fixture(self.rng, n)
                good = [i for i, row in enumerate(g['diagnostics']) if row['eligible']]
                d = objective(x, self.offsets)
                best = min(rank(subset, d, good, len(self.offsets)) for k in range(1, n+1)
                           for subset in itertools.combinations(good, k)
                           if all(g['edges'][j, l] for j, l in itertools.combinations(subset, 2)))
                got = self.engine.select(x, g)
                self.assertTrue(got['exact'])
                self.assertAlmostEqual(got['mean'], best[0])
                self.assertAlmostEqual(got['worst'], best[1])
                self.assertEqual(sum(1 << i for i in got['ids']), best[3])

    def test_mask_boundary_and_ties(self):
        x = np.zeros((64, 6))
        g = dict(edges=~np.eye(64, dtype=bool), diagnostics=[dict(eligible=True) for _ in x])
        self.assertEqual(self.engine.select(x, g)['ids'], list(range(64)))
        g['edges'][:] = False
        self.assertEqual(self.engine.select(x, g)['ids'], [0])
        for row in g['diagnostics'][:-1]:
            row['eligible'] = False
        self.assertEqual(self.engine.select(x, g)['ids'], [63])

    def test_incomplete_search_is_explicit(self):
        x, g = fixture(self.rng, 26)
        g['edges'] = np.arange(26)[:, None]//2 != np.arange(26)//2
        g['diagnostics'] = [dict(eligible=True) for _ in x]
        result = self.engine.select(x, g, limit=27)
        self.assertFalse(result['exact'])
        self.assertEqual(result['nodes'], 27)
        self.assertEqual(len(result['ids']), 13)

    def test_malformed_inputs(self):
        for bad in [[], np.zeros((1, 5)), np.full((4, 6), np.inf), np.zeros((0, 6))]:
            with self.assertRaises(ValueError):
                Selector(self.dll, bad)
        x, g = fixture(self.rng, 8)
        for i, j in [(2, 2), (1, 3)]:
            _, h = fixture(self.rng, 8)
            h['edges'][i, j] = not h['edges'][i, j]
            with self.assertRaises(ValueError):
                self.engine.select(x, h)
        with self.assertRaises(ValueError):
            self.engine.select(x, g, limit=2)
        with self.assertRaises(ValueError):
            self.engine.select(x*float('nan'), g)
        g['diagnostics'] = [dict(eligible=False) for _ in x]
        with self.assertRaises(ValueError):
            self.engine.select(x, g)
