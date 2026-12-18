from itertools import combinations, permutations
import os
import unittest

import numpy as np

from portrait_injective_cover import Cover, predict


def problem(edges, allowed):
    return dict(edges=np.asarray(edges, bool),
                diagnostics=[dict(eligible=bool(x)) for x in allowed])


def oracle(graph, distance):
    eligible = [i for i, d in enumerate(graph['diagnostics']) if d['eligible']]
    groups = [g for n in range(1, len(eligible)+1) for g in combinations(eligible, n)
              if all(graph['edges'][i][j] for i, j in combinations(g, 2))]
    width = max(map(len, groups))

    def rank(target):
        radius = max(min(max(distance[i, j] for i, j in zip(group, receivers))
                         for receivers in permutations(target, len(group))) for group in groups)
        mean = sum(min(distance[i, j] for j in target) for i in eligible)/len(eligible)
        return radius, mean, sum(1 << i for i in target)

    winner = min((g for g in groups if len(g) == width), key=rank)
    return list(winner), rank(winner)[:2]


class ContractTests(unittest.TestCase):
    def test_invalid_observation_before_models(self):
        for bad in (None, np.zeros((32, 32, 3)), np.zeros((64, 64, 3), 'u1')):
            with self.assertRaises(ValueError):
                predict(bad, None, None, None, None, None)

    def test_no_library_relative_to_working_directory(self):
        with self.assertRaises(ValueError):
            Cover('cover.dll')


@unittest.skipUnless(os.environ.get('PORTRAIT_COVER_DLL'), 'build cover.dll first')
class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cover = Cover(os.environ['PORTRAIT_COVER_DLL'])

    def test_center_cannot_represent_two_separate_extremes(self):
        g = problem([[0, 1, 0], [1, 0, 0], [0, 0, 0]], [1]*3)
        result = self.cover.select(g, [[0, 2, 1], [2, 0, 1], [1, 1, 0]])
        self.assertEqual(result, dict(ids=[0, 1], groups=2, bound=1., mean=1/3))

    def test_matching_requires_two_different_destinations(self):
        # At cost 1 both left vertices can reach right vertex 2 but neither
        # can use vertex 3. A many-to-one nearest-neighbor bound misses it.
        g = problem([[0, 1, 0, 0], [1, 0, 0, 0],
                     [0, 0, 0, 1], [0, 0, 1, 0]], [1]*4)
        result = self.cover.select(g, [[0, 1, 1, 2], [1, 0, 1, 2],
                                       [1, 1, 0, 2], [2, 2, 2, 0]])
        self.assertEqual(result['ids'], [2, 3])
        self.assertEqual(result['bound'], 2.)
        self.assertEqual(result['mean'], .5)

    def test_largest_index_and_eligibility(self):
        d = np.ones((31, 31))-np.eye(31)
        g = problem(d, [0]+[1]*30)
        self.assertEqual(self.cover.select(g, d)['ids'], list(range(1, 31)))
        g = problem(np.zeros_like(d), [0]*30+[1])
        self.assertEqual(self.cover.select(g, d)['bound'], 0.)

    def test_against_all_injections(self):
        rng = np.random.default_rng(721)
        for n in range(1, 8):
            for _ in range(14):
                edges = np.triu(rng.random((n, n)) < .53, 1)
                d = np.triu(rng.integers(0, 19, (n, n)), 1)
                d = d+d.T
                valid = rng.random(n) < .83
                valid[0] = True
                g = problem(edges | edges.T, valid)
                expected, values = oracle(g, d)
                actual = self.cover.select(g, d)
                self.assertEqual(expected, actual['ids'])
                self.assertEqual(values, (actual['bound'], actual['mean']))

    def test_invalid_costs_and_graphs(self):
        for n in (0, 32):
            with self.assertRaises(ValueError):
                self.cover.select(problem(np.zeros((n, n)), [1]*n), np.zeros((n, n)))
        costs = [[0, 1], [1, 0]]
        for edges, eligible in (([[0, 1], [0, 0]], [1, 1]), (np.eye(2), [1, 1]),
                                (costs, [0, 0]), (np.zeros((2, 3)), [1, 1])):
            with self.assertRaises(ValueError):
                self.cover.select(problem(edges, eligible), costs)
        for d in ([[1, 1], [1, 0]], [[0, 2], [1, 0]], [[1]],
                  [[0, -2], [-2, 0]], [[0, np.nan], [np.nan, 0]]):
            with self.assertRaises(ValueError):
                self.cover.select(problem(costs, [1, 1]), d)
