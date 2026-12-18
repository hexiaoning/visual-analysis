from itertools import combinations, permutations
import os
import unittest

import numpy as np

import portrait_coherent_detail as detail
from portrait_injective_cover import Cover


def contour_reference(pic):
    """Independent array implementation, including subcell histogram voting."""
    image = pic.astype('d') @ (np.array([29, 150, 77])/256.)
    pieces = []
    for s, mix in ((2, .4), (4, .4), (8, .2)):
        frame = image.reshape(512//s, s, 512//s, s).mean((1, 3))
        gy, gx = np.gradient(frame)
        for x, y, w, h, fraction in ((120, 152, 272, 120, .36), (168, 240, 176, 104, .16),
                                     (136, 312, 240, 112, .30), (80, 96, 352, 352, .18)):
            sl = np.s_[y//s:(y+h)//s, x//s:(x+w)//s]
            a, b = gx[sl], gy[sl]
            z = np.stack([a, b, (a+b)/np.sqrt(2.), (a-b)/np.sqrt(2.)], -1)
            z = np.maximum(0., np.stack([z, -z], -1)).reshape(*a.shape, 8)
            r = a*a+b*b
            z *= (np.sqrt(r/(r+16.))*s*s/256.)[..., None]
            v, u = (np.indices(a.shape)+.5)*(s/16.)+.5
            cells = np.zeros(((h+15)//16+2, (w+15)//16+2, 8))
            for j in (0, 1):
                for i in (0, 1):
                    dx, dy = u.astype(int)+i, v.astype(int)+j
                    votes = (1-abs(dx-u))*(1-abs(dy-v))
                    np.add.at(cells, (dy, dx), z*votes[..., None])
            mass = cells.sum(-1, keepdims=True)
            values = np.concatenate([np.sqrt(cells/(mass+8.)), .5*np.log1p(mass/8.)], -1)
            pieces.append(values.ravel()*np.sqrt(mix*fraction/(cells.size//8)))
    return np.concatenate(pieces)


class Contract(unittest.TestCase):
    def test_reject_malformed_or_missing_input(self):
        for raw in (None, np.zeros((32, 32, 3)), np.zeros((64, 64, 3), 'u1')):
            with self.assertRaises(ValueError):
                detail.predict(raw, *([None]*6))
        with self.assertRaises(ValueError):
            detail.Contours('detail.dll')

    def test_forbidden_matches_are_not_shortcuts(self):
        costs = np.array([[0., 4., 5.], [4., 0., 1.], [5., 1., 0.]])
        d = detail.constrained_costs(costs, costs*.1, 4.)
        self.assertEqual(d[0, 1], .4)
        self.assertGreater(d[0, 2], 1.e8)
        np.testing.assert_array_equal(d, d.T)
        for x in (np.eye(3), np.zeros((3, 4)), -costs, np.full_like(costs, np.nan)):
            with self.assertRaises(ValueError):
                detail.constrained_costs(costs, x, 1.)


@unittest.skipUnless(os.environ.get('PORTRAIT_DETAIL_DLL') and os.environ.get('PORTRAIT_COVER_DLL'),
                     'native libraries not configured')
class NativeDetail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = detail.Contours(os.environ['PORTRAIT_DETAIL_DLL'])
        cls.cover = Cover(os.environ['PORTRAIT_COVER_DLL'])

    def test_native_against_array_reference(self):
        rng = np.random.default_rng(722)
        a = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        faces = [a, a[:, ::-1], np.zeros_like(a), a.copy()]
        got = self.native.distances(faces)
        features = list(map(contour_reference, faces))
        expected = [[np.linalg.norm(x-y) for x in features] for y in features]
        np.testing.assert_allclose(got, expected, atol=2.e-7)
        self.assertEqual(got[0, 3], 0.)
        self.assertGreater(got[0, 1], 0.)

    def test_invalid_buffer_sizes_and_inputs(self):
        face = np.zeros((512, 512, 3), 'u1')
        for pictures in ([], [face]*25, [face[::2]], [face.astype('f')]):
            with self.assertRaises(ValueError):
                self.native.distances(pictures)
        data = face[None]
        out = np.full((1, 1), -10., 'd')
        for count, size in [(0, data.nbytes), (1, data.nbytes-1)]:
            self.assertNotEqual(self.native._run(1, data, size, out, count), 0)
            self.assertEqual(out[0, 0], -10.)

    def test_constrained_assignment_against_exhaustive_pairs(self):
        rng = np.random.default_rng(751)
        for n in range(2, 8):
            for _ in range(12):
                a = rng.random((n, n))
                edges = np.triu(a < .46, 1)
                edges = edges | edges.T
                valid = np.r_[True, rng.random(n-1) < .85]
                ids = np.where(valid)[0].tolist()
                groups = [g for size in range(1, n+1) for g in combinations(ids, size)
                          if all(edges[i, j] for i, j in combinations(g, 2))]
                g = dict(edges=edges, diagnostics=[dict(eligible=v) for v in valid])
                matrices = np.triu(rng.integers(0, 12, (2, n, n)), 1)
                geom, app = (d+d.T for d in matrices)
                width = max(map(len, groups))
                candidates = [c for c in groups if len(c) == width]

                def rank(c, first, second, limit):
                    return max(min((max(second[i, j] for i, j in zip(t, out))
                                    for out in permutations(c, len(t))
                                    if all(first[i, j] <= limit for i, j in zip(t, out))),
                                   default=np.inf) for t in groups)

                optimum = min(rank(c, geom, geom, np.inf) for c in candidates)
                for slack in (0., .1):
                    limit = optimum*(1.+slack)
                    values = {c: rank(c, geom, app, limit) for c in candidates}
                    got = detail.refine(g, geom, app, self.cover, slack=slack)
                    self.assertEqual(got['primary_limit'], limit)
                    self.assertEqual(values[tuple(got['ids'])], min(values.values()))
                    self.assertEqual(got['contour_bound'], min(values.values()))
