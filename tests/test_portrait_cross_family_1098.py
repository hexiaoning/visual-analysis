import unittest
from itertools import combinations

import numpy as np
from portrait_cross_family_1098 import compact, assemble, best_set, pair_audit


class CrossFamilyTest(unittest.TestCase):
    def test_full(self):
        self.assertEqual(best_set([1.]*25, combinations(range(25), 2)), list(range(25)))

    def test_missing(self):
        self.assertEqual(best_set([None]*25, []), [])
        self.assertEqual(best_set([None, -1., -2.], [(0, 1), (1, 2)]), [1, 2])

    def test_compare_exhaustive(self):
        rng = np.random.default_rng(1098)
        for n in range(2, 10):
            for _ in range(10):
                values = rng.normal(size=n)
                edges = {e for e in combinations(range(n), 2) if rng.random() < .6}
                feasible = [s for k in range(n+1) for s in combinations(range(n), k)
                            if set(combinations(s, 2)) <= edges]
                expected = max(feasible, key=lambda s: (len(s), sum(values[i] for i in s)))
                self.assertEqual(best_set(values, edges), list(expected))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            best_set([1., np.nan], [])
        with self.assertRaises(ValueError):
            best_set([1., 2.], [(1, 0)])
        with self.assertRaises(ValueError):
            pair_audit([[1, 0]], [], [], [])

    def test_shared_is_not_a_pair(self):
        result = pair_audit([[True], [True]], [(0, 1)], [0], [])[0]
        self.assertEqual(result['shared'], [0])
        self.assertFalse(result['matches'])

    def test_direction(self):
        result = pair_audit([[False, True, True], [True, True, False]],
                            [(0, 1)], range(3), [(0, 2), (0, 1)])[0]
        self.assertEqual(result['matches'], [(1, 0), (2, 0)])
        self.assertEqual(result['exclusive'], [(2, 0)])

    def test_center(self):
        a = np.zeros((9, 512, 512, 3), 'uint8')
        b = a.copy()
        b[1:] = 10
        z = assemble(a, b, a)
        self.assertEqual(len(z), 25)
        self.assertTrue((z[9:17] == 10).all())
        b[0] = 1
        with self.assertRaises(ValueError):
            assemble(a, b, a)

    def test_shortlist(self):
        a = np.zeros((4, 512, 512, 3), 'uint8')
        a[3, 240:260] = 255
        self.assertEqual(compact(a, [0, 1, 3], [2, 1, 4, 0], 2), [0, 3])
        self.assertEqual(compact(a, [], [1]*4), [])
        with self.assertRaises(ValueError):
            compact(a, [4], [1]*4, 2)