"""Independent interval checks for the native path solver."""
import itertools
import os
import unittest

import numpy as np

import portrait_path_cover as path


def brute(x, sites, targets):
    # Check every crossing, including ones above the lower envelope.
    d = ((x[:, None]-x[list(sites)])**2).mean(2)
    worst = 0.
    means = []
    for i, j in itertools.combinations_with_replacement(targets, 2):
        if i == j and len(targets) > 1:
            continue
        cuts = {0., 1.}
        for a, b in itertools.combinations(range(len(sites)), 2):
            u = d[i, a]-d[i, b]
            v = d[j, a]-d[j, b]
            if u*v < 0.:
                cuts.add(u/(u-v))
        t = np.array(sorted(cuts))
        mid = (t[1:]+t[:-1])/2
        values = np.r_[t, mid]
        z = x[i]+values[:, None]*(x[j]-x[i])
        f = ((z[:, None]-x[list(sites)])**2).mean(2).min(1)
        worst = max(worst, f.max())
        means.append(np.diff(t)@(f[:len(mid)]+4*f[len(t):]+f[1:len(t)])/6)
    return np.sqrt([worst, np.mean(means)])


def problem(g):
    return dict(edges=g, diagnostics=[dict(eligible=True) for _ in g])


@unittest.skipUnless(os.environ.get('PORTRAIT_PATH_DLL'), 'requires native cover')
class TestPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = path.PathCover(os.environ['PORTRAIT_PATH_DLL'])

    def test_interior(self):
        x = np.repeat([[0.], [10.]], 6, axis=1)
        out = self.s.solve(x, problem(~np.eye(2, dtype=bool)), 2)
        self.assertEqual(out['radius'], 5.)
        self.assertEqual(out['t'], .5)
        self.assertAlmostEqual(out['rms'], 5./np.sqrt(3))

    def test_new_site_does_not_change_domain(self):
        x = np.repeat([[0.], [10.], [5.], [100.]], 6, axis=1)
        rec = problem(~np.eye(4, dtype=bool))
        out = self.s.solve(x, rec, 3, targets=[True, True, False, False])
        self.assertEqual(out['ids'], [0, 1, 2])
        self.assertEqual(out['radius'], 2.5)
        out = self.s.solve(x, rec, 1, fixed=[2], targets=[True, False, False, False])
        self.assertEqual(out['radius'], 5.)
        self.assertEqual(out['rms'], 5.)

    def test_exact_with_constraints(self):
        rng = np.random.default_rng(729)
        for k in range(16):
            n = 7
            x = rng.normal(size=(n, 6))
            if k % 3 == 1:
                x[-1] = x[1]
            g = np.triu(rng.random((n, n)) > .25, 1)
            g |= g.T.copy()
            eligible = rng.random(n) > .2
            eligible[0] = True
            rec = dict(edges=g, diagnostics=[dict(eligible=t) for t in eligible])
            domain = rng.random(n) > .3
            domain[0] = True
            fixed = [0] if k % 2 else []
            limit = 1+k % 5
            options = []
            for count in range(1, limit+1):
                for ids in itertools.combinations(np.flatnonzero(eligible), count):
                    if set(fixed) <= set(ids) and all(g[i, j] for i, j in itertools.combinations(ids, 2)):
                        options.append(brute(x, ids, np.flatnonzero(domain)))
            best = min(options, key=lambda v: tuple(np.round(v, 10)))
            answer = self.s.solve(x, rec, limit, fixed=fixed, targets=domain)
            self.assertAlmostEqual(best[0], answer['radius'])
            self.assertAlmostEqual(best[1], answer['rms'])

    def test_degenerate(self):
        for n in [1, 3, 31]:
            out = self.s.solve(np.ones((n, 6)), problem(np.zeros((n, n), bool)), n)
            self.assertEqual(out['radius'], 0.)
            self.assertEqual(out['rms'], 0.)
            self.assertEqual(len(out['ids']), 1)

    def test_prior_conflicts(self):
        x = np.repeat([[0.], [1.], [2.], [4.]], 6, axis=1)
        rec = dict(**problem(~np.eye(4, dtype=bool)), size=3, domain=[True]*4)
        clean = path.retain(x, rec, [0, 1], 3, self.s)
        self.assertEqual(clean['lost'], [])
        self.assertEqual(clean['ids'], [0, 1, 3])
        rec['edges'][0, 1] = rec['edges'][1, 0] = False
        conflicting = path.retain(x, rec, [0, 1, 2], 3, self.s)
        self.assertEqual(len(conflicting['lost']), 1)
        self.assertIn(2, conflicting['ids'])
        self.assertIn(3, conflicting['ids'])
        with self.assertRaises(ValueError):
            path.retain(x, rec, [0, 3], 3, self.s)

    def test_invalid(self):
        x = np.zeros((2, 6))
        rec = problem(np.zeros((2, 2), bool))
        for kw in [dict(fixed=[0, 1]), dict(targets=[False]*2), dict(fixed=[-1])]:
            with self.assertRaises(ValueError):
                self.s.solve(x, rec, 2, **kw)
        with self.assertRaises(ValueError):
            self.s.solve(x+np.nan, rec, 2)
        with self.assertRaises(ValueError):
            self.s.solve(x, problem([[False, True], [False, False]]), 2)
        with self.assertRaises(ValueError):
            path.PathCover('paths.dll')
