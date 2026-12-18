from itertools import combinations
import unittest

import numpy as np

import portrait_balanced_frontier as f


def graph(n, edges=None, bad=()):
    if edges is None:
        edges = ~np.eye(n, dtype=bool)
    return dict(edges=edges, diagnostics=[dict(eligible=i not in bad) for i in range(n)])


class BalancedTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(716)

    def test_optimum_and_radius_against_full_enumeration(self):
        for n in range(2, 10):
            states = self.rng.normal(size=(n, 9))
            targets = self.rng.normal(size=(18, 9))
            edges = np.triu(self.rng.random((n, n)) < .73, 1)
            edges = edges | edges.T
            g = graph(n, edges, [0])
            subsets = [list(ids) for j in range(1, n) for ids in combinations(range(1, n), j)
                       if all(edges[a, b] for a, b in combinations(ids, 2))]
            cost = f.distances(states, targets)
            lost = cost-cost[1:].min(0)
            risk = .68*lost/(.18+cost[1:].min(0))+.22*lost+.10*cost
            best = min(f.score(risk[s].min(0)) for s in subsets)
            result = f.choose(states, targets, g)
            self.assertIn(sorted(result['ids']), subsets)
            self.assertAlmostEqual(best, result['loss'])
            optimum = min(f.radius(states, g, s)['radius'] for s in subsets)
            bound = f.minimax(states, g)
            self.assertAlmostEqual(optimum, bound['radius'])
            self.assertIn(bound['ids'], subsets)
            self.assertGreater(bound['witness'], 0)

    def test_continuous_excess_bound_and_tight_witness(self):
        x = self.rng.normal(size=(17, 9))
        ids = [1, 5, 12]
        result = f.radius(x, graph(len(x)), ids)
        y = np.vstack([x[result['witness']], self.rng.normal(size=(128, 9))])
        d = np.linalg.norm((x[:, None]-y)*f.WEIGHT, axis=-1)/np.sqrt(6)
        regret = d[ids].min(0)-d.min(0)
        self.assertAlmostEqual(result['radius'], regret[0])
        self.assertLessEqual(regret.max(), result['radius']+1.e-12)
        self.assertEqual(f.radius(x, graph(len(x)), list(range(17)))['radius'], 0.)

    def test_invalid_selections_and_budget(self):
        x = self.rng.normal(size=(5, 9))
        g = graph(5, np.zeros((5, 5), bool), [0])
        for ids in ([], [0], [3, 4], [1, 1], [5], [-1]):
            with self.assertRaises(ValueError):
                f.radius(x, g, ids)
        with self.assertRaises(ValueError):
            f.minimax(np.zeros((38, 9)), graph(38))
        with self.assertRaises(ValueError):
            list(f.combinations(x, x, g, 9))
        with self.assertRaises(ValueError):
            f.choose(x, x, graph(6))

    def test_one_region_cannot_substitute_for_whole_face(self):
        x = np.zeros((3, 9))
        x[0, :2] = 3.
        x[1, 3:6] = 3.
        x[2, 2] = 3.
        y = np.zeros((1, 9))
        self.assertGreater(f.distances(x, y).min(), 0.)
        recipes = list(f.combinations(x, y, graph(3)))
        self.assertEqual(len(recipes), 1)
        for cols, j in zip(f.REGIONS, recipes[0]):
            self.assertTrue(np.all(x[j, cols] == 0.))

    def test_recipe_constraints_and_determinism(self):
        x = self.rng.normal(size=(29, 9))
        g = graph(29, bad=[1, 4, 8])
        y = f.uncertainty(x, self.rng.normal(size=(23, 9)), self.rng.normal(size=(84, 6)), x[0])
        a = list(f.combinations(x, y, g))
        self.assertEqual(a, list(f.combinations(x, y, g)))
        self.assertTrue(1 <= len(a) <= 8)
        self.assertTrue(all(len(set(t)) > 1 and not set(t)&{1, 4, 8} for t in a))
        self.assertEqual(list(f.combinations(x*0, y, g)), [])
        with self.assertRaises(ValueError):
            f.uncertainty(x, x, np.zeros((84, 6)), [float('nan')]*9)

    def test_sensor_constraints_and_unmodified_bands(self):
        raw = np.full((32, 32, 3), 116, 'u1')
        parents = []
        for _ in range(3):
            p = np.full((512, 512, 3), 116, 'u1')
            p[144:400, 144:368] = self.rng.integers(72, 160, (256, 224, 3), dtype='u1')
            p[144:400, 144:368] = f.cover.CAMERA.project_smooth(raw[9:25, 9:23], p[144:400, 144:368])
            parents.append(p)
        out = f.splice(raw, *parents)
        self.assertTrue(f.cover.CAMERA.contains(raw, out))
        for p, region in zip(parents, (slice(244), slice(268, 308), slice(332, None))):
            np.testing.assert_array_equal(p[region], out[region])
        np.testing.assert_array_equal(out[:, :144], parents[0][:, :144])
        with self.assertRaises(ValueError):
            f.splice(raw+1, *parents)

    def test_uniform_parent_roundtrip(self):
        pic = self.rng.integers(0, 256, (512, 512, 3), dtype='u1')
        raw = ((pic.astype('i').reshape(32, 16, 32, 16, 3).sum((1, 3))+128)//256).astype('u1')
        np.testing.assert_array_equal(f.splice(raw, pic, pic, pic), pic)
