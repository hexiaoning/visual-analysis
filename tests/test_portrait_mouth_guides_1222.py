import unittest
from itertools import combinations
import numpy as np

from portrait_mouth_guides_1222 import choose, expand, lips, reconcile


def row(match=.95):
    return dict(match=match, detector=.8, feature=.8, eye=.8, train=.8,
                raw_eye=.8, raw_other=.8, clarity=2., periodicity=.01,
                inner=[.8]*4, clear=True)


class MouthTests(unittest.TestCase):
    def test_distinct_set(self):
        rows = [row(), row(.94), row(.93), row(.91), row(.90)]
        self.assertEqual(choose(rows, [(0,1),(1,2),(2,3),(3,1)]), [1,2,3])
        self.assertEqual(choose(rows, []), [0])
        rows[3]['inner'][2] = .59
        self.assertEqual(choose(rows, [(0,1),(1,2),(2,3),(3,1)]), [0,1])

    def test_quality_floor(self):
        rows = [row(), row(.8), row(.78), row(.77)]
        self.assertEqual(choose(rows, [(1,2),(2,3),(3,1)]), [0])
        rows[0]['feature'] = np.nan
        self.assertEqual(choose(rows, list(combinations(range(4),2))), [1,2,3])
        self.assertEqual(choose([row(.2)], []), [])

    def test_clique_matches_exhaustive_search(self):
        rng = np.random.default_rng(123)
        for _ in range(20):
            rows = [row(x) for x in np.linspace(.97,.75,8)]
            links = [e for e in combinations(range(8),2) if rng.random()<.6]
            ids = choose(rows, links)
            candidates = [group for n in range(1,9)
                          for group in combinations(range(8),n)
                          if .35*(.97-rows[group[0]]['match'])<=.025
                          and all(e in links for e in combinations(group,2))]
            self.assertIn(tuple(ids), candidates)
            self.assertEqual(len(ids), max(map(len,candidates)))

    def test_grid(self):
        rng = np.random.default_rng(10)
        raw = rng.integers(10,220,(512,512,3),dtype='u1')
        eyes = np.stack([raw]*4)
        eyes[1:,230:250] = 90
        pts = np.zeros((98,2), dtype='f')
        pts[60:68], pts[68:76] = [190,240], [322,240]
        pts[76], pts[82] = [200,371], [312,371]
        pts[90], pts[94] = [256,365], [256,377]
        a = expand(raw, eyes, pts, lambda z:z)
        self.assertEqual(len(a),12)
        np.testing.assert_array_equal(a[:4],eyes)
        np.testing.assert_array_equal(a[:4,:300],a[4:8,:300])
        self.assertGreater(np.count_nonzero(a[4]!=a[8]), 500)
        b = reconcile(raw, a)
        np.testing.assert_array_equal(b[0],raw)
        with self.assertRaises(ValueError):
            lips(raw, pts, np.inf)
        with self.assertRaises(ValueError):
            expand(raw, eyes, pts, lambda z:z[:100])