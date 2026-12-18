import os
import unittest

import numpy as np
import cv2

from portrait_partial_aperture import Aperture, CAMERA, MODES, UnsupportedGeometry, choose


@unittest.skipUnless(os.environ.get('PORTRAIT_APERTURE_DLL'), 'Requires native aperture operator')
class ApertureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Aperture(os.environ['PORTRAIT_APERTURE_DLL'])

    def setUp(self):
        self.points = np.zeros((98, 2), np.float32)
        self.pic = np.full((512, 512, 3), 170, 'u1')
        contour = np.float32([[-32, 0], [-22, -8], [0, -12], [21, -9],
                              [32, 0], [21, 7], [0, 10], [-22, 7]])
        for i, x in ((60, 192), (68, 320)):
            self.points[i:i+8] = contour+[x, 230]
            cv2.ellipse(self.pic, (x, 230), (32, 11), 0., 0., 360., (215,)*3, -1)
            cv2.circle(self.pic, (x, 230), 10, (50,)*3, -1)
            cv2.line(self.pic, (x-20, 221), (x+20, 221), (38,)*3, 2)

    def test_geometric_core_preserved_independent_of_native_mask(self):
        original = self.pic.copy()
        for amount, bias in MODES:
            result, mask = self.native.draw(self.pic, self.points, amount, bias)
            self.assertTrue(CAMERA.contains(CAMERA.forward(original), result))
            np.testing.assert_array_equal(original, self.pic)
            np.testing.assert_array_equal(result[:160], original[:160])
            self.assertGreater(np.count_nonzero(result != original), 400)
            for i in (60, 68):
                pts = self.points[i:i+8]
                for x in range(int(pts[0, 0])+1, int(pts[4, 0])):
                    top = np.interp(x, pts[:5, 0], pts[:5, 1])
                    lo = pts[[0, 7, 6, 5, 4]]
                    bottom = np.interp(x, lo[:, 0], lo[:, 1])
                    shift = amount*max(0., bottom-top-2.)
                    start = int(np.ceil(top+bias*shift+1e-6))
                    end = int(np.floor(bottom-(1.-bias)*shift-1e-6))+1
                    np.testing.assert_array_equal(result[start:end, x], original[start:end, x])
                    self.assertTrue(np.all(mask[start:end, x] == 1))

    def test_exact_integer_sums_for_roll_clipping_and_color(self):
        rng = np.random.default_rng(725)
        for angle in (-20., 0., 15.):
            mat = cv2.getRotationMatrix2D((256., 230.), angle, .94)
            pts = cv2.transform(self.points[None], mat)[0]
            for scale in (2, 256):
                base = rng.integers(0, scale, size=self.pic.shape, dtype=np.uint8)
                if scale == 2:
                    base *= 255
                for amount, bias in (*MODES, (.85, .85)):
                    out, mask = self.native.draw(base, pts, amount, bias)
                    np.testing.assert_array_equal(CAMERA.blocks(base).sum(1), CAMERA.blocks(out).sum(1))
                    np.testing.assert_array_equal(out[mask != 2], base[mask != 2])
                    self.assertGreater(np.sum(mask == 1), 100)

    def test_identity_and_noncontiguous(self):
        pic = self.pic[:, ::-1]
        out, _ = self.native.draw(pic, self.points, 0., .6)
        np.testing.assert_array_equal(pic, out)
        a, _ = self.native.draw(pic, self.points, *MODES[0])
        b, _ = self.native.draw(pic.copy(), self.points, *MODES[0])
        np.testing.assert_array_equal(a, b)

    def test_reject_malformed(self):
        for amount, bias in ((-.001, .6), (.9, .2), (.5, 0.), (np.nan, .4)):
            with self.assertRaises(ValueError):
                self.native.draw(self.pic, self.points, amount, bias)
        for i in (0, 1, 2):
            p = self.points.copy()
            if i == 0:
                p[[61, 62]] = p[[62, 61]]
            elif i == 1:
                p[68:76] = p[60:68]
            else:
                p[62, 1] += 40
            with self.assertRaises(UnsupportedGeometry):
                self.native.draw(self.pic, p, *MODES[0])


class ChoiceTests(unittest.TestCase):
    def test_only_distinct_bilateral_changes_with_an_open_core(self):
        graph = dict(edges=~np.eye(7, dtype=bool), diagnostics=[dict(eligible=True) for _ in range(7)])
        gaps = np.array([[15, 14], [1, 1], [14, 14], [10, 12], [9, 10], [8, 13], [2, 2]])
        def select():
            return choose(graph, gaps, [0, 1], [3, 4, 5, 6], [2]*4)
        self.assertEqual(select(), [0, 1, 3, 4])
        graph['edges'][3, 4] = graph['edges'][4, 3] = False
        self.assertEqual(select(), [0, 1, 4])
        graph['diagnostics'][4]['eligible'] = False
        self.assertEqual(select(), [0, 1, 3])
        graph['edges'][0, 3] = graph['edges'][3, 0] = False
        self.assertEqual(select(), [0, 1])
        graph['edges'][0, 3] = True
        with self.assertRaises(ValueError):
            select()

    def test_replacement_is_exact_at_fixed_count(self):
        from itertools import combinations
        from portrait_partial_aperture import replace

        rng = np.random.default_rng(654)
        for _ in range(64):
            allowed = rng.random(35) < .6
            ids = [3, 7, 28]
            allowed[ids] = True
            tri = np.triu(rng.random((35, 35)) < .72, 1)
            edges = tri | tri.T
            for a, b in combinations(ids, 2):
                edges[a, b] = edges[b, a] = True
            tri = np.triu(rng.random((35, 35)), 1)
            cost = tri+tri.T
            allowed[27:31] = [False, True, False, False]
            result = replace(ids, allowed, edges, cost)
            pool = []
            for pair in combinations([j for j in range(35) if allowed[j] and j != 28], 2):
                option = [*pair, 28]
                if pair[-1] < 31 or not all(edges[i, j] for i, j in combinations(option, 2)):
                    continue
                pool.append(option)
            def rank(part):
                nearest = cost[allowed][:, part].min(axis=1)
                return nearest.max(), nearest.mean()
            self.assertEqual(result['tried'], len(pool))
            self.assertEqual(rank(result['ids']), min(map(rank, pool+[ids])))
            self.assertEqual(len(set(result['ids'])), 3)
            self.assertIn(28, result['ids'])

    def test_report_graph_matches_local_indices(self):
        from unittest.mock import patch
        from portrait_partial_aperture import expand

        parent = np.full((512, 512, 3), 128, dtype='u1')
        marks = np.zeros((98, 2), 'f')
        marks[60:68] = [192, 227]
        marks[68:76] = [320, 227]
        marks[76] = [201, 350]
        marks[82] = [311, 350]
        rec = dict(points=[marks]*31, groups=dict(blink=[3]))

        class InvalidOperator:
            def draw(self, *args):
                raise UnsupportedGeometry()

        def local(items, positions):
            n = len(items)
            return None, dict(edges=(~np.eye(n, dtype=bool)).tolist(),
                              diagnostics=[dict(eligible=True) for _ in items])

        with patch('portrait_expression_sampler.graph', side_effect=local):
            pics, report = expand(CAMERA.forward(parent), [parent]*31, rec, None, InvalidOperator())
        self.assertEqual(len(pics), 35)
        self.assertEqual(report['mapping'], [0, 3, 4, 31, 32, 33, 34])
        self.assertEqual(report['ids'], [3])
        self.assertEqual(report['edges'], (~np.eye(7, dtype=bool)).tolist())
        self.assertTrue(all(not d['eligible'] for d in report['diagnostics'][-4:]))
