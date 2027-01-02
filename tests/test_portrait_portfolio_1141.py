import unittest
from itertools import combinations
from random import Random

from portrait_exposure_replay_1038 import choose
from portrait_portfolio_1141 import portfolio


class PortfolioTests(unittest.TestCase):
    def test_matches_exhaustive_search(self):
        rng = Random(1141)
        for n in range(1, 17):
            for density in (.2, .65, .95):
                values = [rng.random() if rng.random() > .1 else None for _ in range(n)]
                links = [p for p in combinations(range(n), 2) if rng.random() < density]
                report = portfolio(values, links)
                self.assertTrue(report['exact'])
                self.assertEqual(report['ids'], choose(values, links))

    def test_cross_batch_and_direct_blockers(self):
        values = [.5]*40
        values[30] = None
        out = portfolio(values, [(0, 17), (0, 39), (17, 39), (2, 39)])
        self.assertEqual(out['ids'], [0, 17, 39])
        self.assertEqual(out['blockers'][2], [0, 17])
        self.assertNotIn(30, out['blockers'])

    def test_budget_and_invalid_values(self):
        out = portfolio([1., .2, .3], [(1, 2)], budget=1)
        self.assertFalse(out['exact'])
        self.assertEqual(out['blockers'], {1: [0], 2: [0]})
        self.assertEqual(portfolio([None]*24, [])['ids'], [])
        for values, links in (([], []), ([float('nan')], []), ([1], [(0, 1)])):
            with self.assertRaises(ValueError):
                portfolio(values, links)

    def test_reserve_must_differ_from_every_primary(self):
        from portrait_portfolio_1141 import rank
        row = dict(clear=True, detector=.7, feature=.8, eye=.9, train=.9,
                   raw_eye=.8, raw_other=.8, inner=[.8]*4, match=.9,
                   clarity=2., periodicity=.02)
        report = rank([row]*4, [.8, .8, None, None], [(0, 1), (0, 2), (0, 3), (1, 3)])
        self.assertEqual(report['ids'], [0, 1])
        self.assertEqual(report['review']['ids'], [3])

    def test_flat_cheeks_do_not_require_absolute_edge_strength(self):
        import numpy as np
        from portrait_portfolio_1141 import guard
        raw = np.full((512, 512, 3), 100, np.uint8)
        values = guard(raw, [raw, raw], [dict(detector=.5)]*2, [.7, None])
        self.assertEqual(values, [.95, None])