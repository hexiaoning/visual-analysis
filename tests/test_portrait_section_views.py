import os
import unittest

import numpy as np

import portrait_section_views as charts
import cv2


def landmarks():
    p = np.tile([256., 256.], (98, 1))
    p[60:68] = [192., 222.]
    p[68:76] = [320., 222.]
    p[33:42] = [192., 190.]
    p[42:51] = [320., 190.]
    p[55], p[59] = [229., 287.], [283., 287.]
    p[76], p[82] = [205., 359.], [307., 359.]
    p[90], p[94] = [256., 343.], [256., 357.]
    return p


class ChartTests(unittest.TestCase):
    def test_library_and_input_checks(self):
        with self.assertRaises(ValueError):
            charts.Sections('ambiguous.dll')
        with self.assertRaises(ValueError):
            charts.render(np.zeros((32, 32, 3)), None, None, None, None)

    def test_consensus(self):
        raw = np.full((32, 32, 3), 111, np.uint8)
        pic = np.full((512, 512, 3), 111, np.uint8)
        for output in charts.consensus(raw, [pic]*4):
            np.testing.assert_array_equal(output, pic)
        with self.assertRaises(ValueError):
            charts.consensus(raw, [pic]*3+[pic+1])

    def test_replacement_matches_exhaustive_search(self):
        from itertools import combinations
        rng = np.random.default_rng(15)
        for _ in range(12):
            graph = np.triu(rng.random((9, 9)) > .25, 1)
            graph |= graph.T.copy()
            rec = dict(edges=graph, diagnostics=[dict(eligible=i != 3) for i in range(9)])
            values = rng.normal(size=(9, 5))
            gap = np.linalg.norm(values[:, None]-values, axis=2)
            rows = []
            for n in range(1, 7):
                for ids in combinations([0, 1, 2, 4, 5, 6, 7, 8], n):
                    if sum(i >= 4 for i in ids) > 3:
                        continue
                    if not all(graph[i, j] for i, j in combinations(ids, 2)):
                        continue
                    err = gap[:, ids].min(1)
                    a = (err[:3].mean()+err[4:].mean())/2
                    b = ((err[:3]**4).mean()+(err[4:]**4).mean())/2
                    rows.append((.6*a+.4*b**.25, list(ids)))
            result = charts._representatives(gap, rec, 4, 3)
            self.assertAlmostEqual(result['loss'], min(rows)[0])
            self.assertEqual(result['ids'], min(rows)[1])

    def test_coverage(self):
        from unittest.mock import patch
        pic = np.full((512, 512, 3), 111, np.uint8)
        points = [landmarks()]*11
        with self.assertRaises(ValueError):
            charts.choose([pic], [pic]*10, points, limit=4)
        with self.assertRaises(ValueError):
            charts.choose([pic], [pic]*9+[pic-1], points)
        states = np.repeat(np.arange(11)[:, None], 6, axis=1)
        edges = ~np.eye(11, dtype=bool)
        edges[10, 0] = edges[0, 10] = False
        rec = dict(edges=edges, diagnostics=[dict(eligible=i != 9) for i in range(11)])
        with patch('portrait_expression_sampler.graph', return_value=(states, rec)):
            result = charts.choose([pic], [pic]*10, points)
            self.assertEqual(len(set(result['added'])), 3)
            self.assertTrue(all(j < 8 for j in result['added']))
            self.assertTrue((np.diff(result['trace']) < 0).all())


@unittest.skipUnless(os.environ.get('PORTRAIT_SECTION_DLL'), 'requires native maps')
class SectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sections = charts.Sections(os.environ['PORTRAIT_SECTION_DLL'])

    def test_range(self):
        for view in [(1.,), (1., 0, 1., np.nan, 0, 0), (.6, 0, 1., 0, 0, 0)]:
            with self.assertRaises(ValueError):
                self.sections.maps(view)

    def test_inverse(self):
        grid = np.moveaxis(np.indices((512, 512), dtype='f')[::-1], 0, -1)
        f, b, _ = self.sections.maps((1, 0, 1, 0, 0, 0))
        np.testing.assert_array_equal(f, grid)
        np.testing.assert_array_equal(b, grid)
        for view in charts.VIEWS:
            f, b, w = self.sections.maps(view)
            dx = np.diff(f, axis=1)[:-1]
            dy = np.diff(f, axis=0)[:, :-1]
            self.assertTrue((dx[:, :, 0]*dy[:, :, 1] > dx[:, :, 1]*dy[:, :, 0]).all())
            self.assertTrue((w[0] == 0).all() and w.min() == 0 and w.max() == 1)
            inside = ((f >= 1) & (f <= 510)).all(2)
            self.assertFalse(w[~inside].any())
            restored = cv2.remap(b, f, None, cv2.INTER_LINEAR)
            np.testing.assert_allclose(restored[inside], grid[inside], atol=.06, rtol=0)
