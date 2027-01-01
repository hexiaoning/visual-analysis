import unittest
import numpy as np

from portrait_coverage_rank_1035 import consensus, ensemble, train, utility


class RankTest(unittest.TestCase):
    def test_exclude(self):
        groups = [(v, [[1], [2]], [1., 0.]) for v in ('a', 'b', 'c')]
        before = ensemble(groups, 'a')
        groups[0] = ('a', [[0], [0]], [0., 1.])
        np.testing.assert_array_equal(before, ensemble(groups, 'a'))
        self.assertTrue((before < 0).all())

    def test_group_shift(self):
        a = train([('b', [[1], [3]], [.2, .4])], 'a')
        b = train([('b', [[4], [6]], [.5, .7])], 'a')
        np.testing.assert_allclose(a, b)

    def test_quality(self):
        record = dict(s=.6, fixed=dict(g=.7, energy=[1., 1.], score=[.3, .4]))
        self.assertEqual(utility([record]), 1.)
        self.assertEqual(utility([dict(fixed=None)]), 0.)
        record['fixed']['energy'][1] = .5
        self.assertLess(utility([record]), .5)

    def test_votes(self):
        rows = [dict(x=[j], eye=1., train=1., noise=0., detail=[1.]*4) for j in range(3)]
        rows[2]['detail'][0] = .1
        rank, pred, votes = consensus(rows, np.array([[1], [-1], [1]]), 0)
        self.assertEqual(rank, [1, 0])
        self.assertEqual(votes, [1, 2, 0])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            ensemble([('a', [[1]], [1])], 'a')
        with self.assertRaises(ValueError):
            train([('a', [[np.nan]], [1])], 'b')

    def test_hard_guard(self):
        from portrait_coverage_rank_1035 import protect
        model = np.zeros(9), np.ones(9)
        rows = [dict(detail=[1.]*4, eye=.8, train=.8, x=[1.]*14),
                dict(detail=[.8]*4, x=[1.]*14)]
        record = dict(anchor=0, ids=[1])
        self.assertEqual(protect(record, rows, model, True)['ids'], [0])
        self.assertEqual(protect(record, rows, model, False)['ids'], [])
        rows[1]['detail'] = [1.]*4
        self.assertEqual(protect(record, rows, model, True)['ids'], [1])