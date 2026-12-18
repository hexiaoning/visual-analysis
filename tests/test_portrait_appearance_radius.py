from itertools import combinations
import unittest
import numpy as np

import portrait_appearance_radius as radius
from portrait_balanced_frontier import predict, select_final
from portrait_texture_alignment import aligned_error


class AppearanceRadiusTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(842)
        self.x = rng.normal(size=(10, 9))
        self.a = rng.normal(size=(10, 9, 65)).astype('f')
        mask = np.triu(rng.random((10, 10)) < .65, 1)
        self.g = dict(states=self.x, edges=mask | mask.T,
                      diagnostics=[dict(eligible=i != 2) for i in range(10)])
        self.g['chosen'] = dict(ids=[1])

    def test_unseen_targets_and_different_shifts(self):
        rng = np.random.default_rng(716)
        for tolerances in [(1, 1), (.01, 1), (1, .01)]:
            d = radius.pairwise(self.x, self.a, tolerances)
            selected = radius.solve(d, self.g)
            for _ in range(30):
                a = rng.normal(size=(9, 65)).astype('f')
                z = rng.normal(size=6)
                error = np.maximum([aligned_error(a, t)/tolerances[0] for t in self.a],
                                   np.mean((self.x[:, :6]-z)**2, 1)**.5/tolerances[1])
                self.assertTrue(np.all(abs(error[:, None]-error) <= d+1.e-5))
                self.assertLessEqual(error[selected['ids']].min()-error.min(), selected['bound']+1.e-5)

    def test_offset_difference_counted_when_centers_equal(self):
        a = np.zeros((2, 9, 7))
        a[1, 8] = 6.
        d = radius.pairwise(np.zeros((2, 9)), a, (1., 1.))
        self.assertAlmostEqual(d[0, 1], 6./np.sqrt(2.))
        np.testing.assert_array_equal(d.diagonal(), 0.)

    def test_optimum_with_quality_conflicts(self):
        d = radius.pairwise(self.x, self.a)
        selected = radius.solve(d, self.g)
        self.assertNotIn(2, selected['ids'])
        self.assertEqual(len(selected['nearest']), 10)
        possibilities = [s for n in range(1, 10)
                         for s in combinations([i for i in range(10) if i != 2], n)
                         if all(self.g['edges'][i, j] for i, j in combinations(s, 2))]
        best = min(d[list(s)].min(0).max() for s in possibilities)
        self.assertAlmostEqual(selected['bound'], best)
        for i, j in enumerate(selected['nearest']):
            self.assertIn(j, selected['ids'])
            self.assertAlmostEqual(d[i, j], d[selected['ids'], i].min())

    def test_selection_modes(self):
        pics = [np.full((512, 512, 3), j, dtype='u1') for j in range(10)]
        self.assertEqual(select_final(pics, self.g, 'balanced'), self.g['chosen'])
        self.assertIn('bound', select_final(pics, self.g, 'appearance'))
        self.assertIn('radius', select_final(pics, self.g, 'minimax'))
        with self.assertRaises(ValueError):
            predict(*([None]*9), selection='oracle')

    def test_reject_nonfinite_or_incomplete_input(self):
        for bad in [self.a[:, :8], self.a[:-1], self.a*np.nan]:
            with self.assertRaises(ValueError):
                radius.pairwise(self.x, bad)
        for bad in [np.eye(10), np.zeros((8, 8)), np.full((10, 10), np.nan)]:
            with self.assertRaises(ValueError):
                radius.solve(bad, self.g)
        with self.assertRaises(ValueError):
            radius.pairwise(self.x, self.a, (0., 1.))
