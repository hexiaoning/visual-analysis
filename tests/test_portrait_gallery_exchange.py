import unittest
from itertools import combinations
import numpy as np

import portrait_gallery_exchange as gallery


def graph(edge, valid=None):
    if valid is None:
        valid = [True]*len(edge)
    return {'edges': edge.tolist(), 'diagnostics': [dict(eligible=y) for y in valid]}


def line(x):
    return np.pad(np.asarray(x, float)[:, None], ((0, 0), (0, 5)))


class GalleryTests(unittest.TestCase):
    def test_center_conflicts_with_both_endpoints(self):
        # Only the two leftmost points can be displayed together.
        e = np.zeros((4, 4), bool)
        e[0, 2] = e[2, 0] = True
        x = line([-1, 2, -.8, 3])
        t = np.zeros((4, 4))
        fixed = gallery.solve(x, t, graph(e), [0, 2])
        flex = gallery.solve(x, t, graph(e), [0, 2], exact=False)
        self.assertEqual(fixed['ids'], [0, 2])
        self.assertEqual(flex['ids'], [1])
        self.assertLess(flex['bound'], fixed['bound'])

    def test_variable_cover_against_all_sizes(self):
        rng = np.random.default_rng(972)
        for _ in range(40):
            e = rng.random((8, 8)) < .65
            e &= e.T.copy()
            np.fill_diagonal(e, False)
            cost = rng.random((6, 8))
            feasible = [j for n in range(1, 5) for j in combinations(range(8), n)
                        if all(e[a, b] for a, b in combinations(j, 2))
                        and cost[:, j].min(1).max() <= .55]
            ids = gallery._cover(cost, .55, 255, list(map(gallery.mask, e)), 4,
                                 set(), [2000], exact=False)
            self.assertEqual(bool(feasible), bool(ids))
            if ids:
                self.assertIn(tuple(sorted(ids)), feasible)

    def test_continuous_reference(self):
        for a, b in ((-1, 1), (2, 5), (-3, 1), (2, 2), (-9, 2), (0, 0)):
            d = line([a, b])
            low, high, z, w = gallery.envelope(d)
            # A concave quadratic on each of the two Voronoi intervals.
            expected = max(min((t-a)**2, (t-b)**2)-2*t*t
                           for t in (-a, -b, (a+b)*.5))
            self.assertAlmostEqual(high, expected)
            self.assertAlmostEqual(low, expected)
            self.assertTrue(np.all(w >= 0))
            self.assertAlmostEqual(sum(w), 1.)
            np.testing.assert_allclose(z, -w@d)

    def test_dual_bound_for_unseen_targets(self):
        rng = np.random.default_rng(91)
        for k in (1, 3, 10, 22):
            d = rng.normal(size=(k, 6))
            low, high, z, w = gallery.envelope(d)
            self.assertLessEqual(low, high+1.e-10)
            self.assertAlmostEqual(low, ((z-d)**2).sum(1).min()-2*z@z)
            self.assertAlmostEqual(high, w@(d*d).sum(1)+np.linalg.norm(w@d)**2)
            other = rng.normal(size=(100, 6))
            gap = ((other[:, None]-d)**2).sum(2).min(1)-2*(other**2).sum(1)
            self.assertLessEqual(gap.max(), high+1.e-10)

    def test_symmetric_mixture_beats_individual_neighbors(self):
        e = ~np.eye(3, dtype=bool)
        a = gallery.solve(line([-1, 0, 1]), np.zeros((3, 3)), graph(e), [0, 1])
        self.assertEqual(set(a['ids']), {0, 2})
        self.assertLessEqual(a['bound'], 1.001)
        self.assertLessEqual(a['lower'], 1.)
        self.assertAlmostEqual(a['initial'], np.sqrt(2), places=4)

    def test_texture_constraint_and_exact_size(self):
        e = ~np.eye(5, dtype=bool)
        t = np.zeros((5, 5))
        t[4, :4] = t[:4, 4] = 16.
        e[0, 4] = e[4, 0] = False
        r = gallery.solve(line([0]*5), t, graph(e), [0, 1])
        self.assertIn(4, r['ids'])
        self.assertNotIn(0, r['ids'])
        self.assertEqual(len(r['ids']), 2)
        self.assertLess(r['bound'], .005)

    def test_discrete_oracle_with_exhaustive_comparison(self):
        rng = np.random.default_rng(186)
        for _ in range(64):
            e = rng.random((8, 8)) < .73
            e &= e.T.copy()
            np.fill_diagonal(e, False)
            ok = rng.random(8) >= .15
            cost = rng.uniform(size=(7, 8))
            feasible = [j for j in combinations(np.flatnonzero(ok), 3)
                        if all(e[a, b] for a, b in combinations(j, 2))
                        and cost[:, j].min(1).max() <= .62]
            ids = gallery._cover(cost, .62, gallery.mask(ok), list(map(gallery.mask, e)),
                                 3, set(), [10000])
            if feasible:
                self.assertIn(tuple(sorted(ids)), feasible)
            else:
                self.assertIsNone(ids)

    def test_random_scalar_global_optima(self):
        rng = np.random.default_rng(253)
        for _ in range(12):
            x = np.sort(rng.normal(size=7))
            a = gallery.solve(line(x), np.zeros((7, 7)), graph(~np.eye(7, dtype=bool)), [0, 1, 2])
            def true_cost(ids):
                y = x[list(ids)]
                z = np.r_[(y[:-1]+y[1:])/2., (2*x[:, None]-y).ravel()]
                return np.max(np.min((z[:, None]-y)**2, 1)-2*np.min((z[:, None]-x)**2, 1))
            best = min(map(true_cost, combinations(range(7), 3)))
            self.assertLessEqual(a['lower']**2, best+1.e-8)
            self.assertLessEqual(true_cost(a['ids']), a['bound']**2+1.e-8)
            self.assertLessEqual(a['bound']**2-best, max(1.1e-5, .0011*a['bound']**2))

    def test_budget_retains_feasible_incumbent(self):
        e = ~np.eye(7, dtype=bool)
        e[3, 4] = e[4, 3] = False
        r = gallery.solve(line(range(7)), np.zeros((7, 7)), graph(e, [True]*6+[False]),
                          [0, 1, 2], nodes=1)
        self.assertEqual(r['ids'], [0, 1, 2])
        self.assertEqual(len(r['certificate']), 6)
        self.assertLessEqual(r['bound'], r['initial'])

    def test_bad_data(self):
        e = ~np.eye(2, dtype=bool)
        t = np.zeros((2, 2))
        for bad in ([], [1, 1], [2], [-1]):
            with self.assertRaises(ValueError):
                gallery.solve(line([1, 2]), t, graph(e), bad)
        with self.assertRaises(ValueError):
            gallery.solve(line([1, np.inf]), t, graph(e), [0])
        with self.assertRaises(ValueError):
            gallery.solve(line([1, 2]), t, graph(e, [False, True]), [0])
        with self.assertRaises(ValueError):
            gallery.solve(line([1, 2]), t+np.eye(2), graph(e), [0])
        with self.assertRaises(ValueError):
            gallery.solve(line([1, 2]), t, graph(~e), [0])
