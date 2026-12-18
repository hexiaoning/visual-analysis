import os
import unittest

import numpy as np

import portrait_conditional_surface as model


class Tests(unittest.TestCase):
    def test_chart(self):
        p = np.zeros((98, 2))
        p[60] = [155., 235.]
        p[64] = [202., 238.]
        f = model.chart(p, 0)
        np.testing.assert_allclose(f@[23.5, 31.5, 1.], p[60])
        np.testing.assert_allclose(f@[71.5, 31.5, 1.], p[64])
        with self.assertRaises(ValueError):
            model.chart(p, 1)

    def test_modes(self):
        t = np.zeros((4, 9))
        t[:, 0] = [8., 12., 13., 17.]
        t[1, 6] = -1.
        t[:, 4] = [0., 7., 7., 15.]
        t[:, 8] = [60., 22., 42., 45.]
        for oral in (False, True):
            np.testing.assert_array_equal(model.strata(t, oral), np.arange(4))
        with self.assertRaises(ValueError):
            model.strata(t[:, :8], False)

    def test_camera(self):
        rng = np.random.default_rng(2)
        q = rng.integers(0, 256, (512, 512, 3), 'u1')
        raw = model.joint.CAMERA.forward(q)
        out = model.apply(raw, q, rng.normal(0., 25., (512, 512)), .93)
        self.assertTrue(model.joint.CAMERA.contains(raw, out))
        self.assertTrue(np.any(q != out))
        np.testing.assert_array_equal(q[:112], out[:112])
        with self.assertRaises(ValueError):
            model.apply(raw, q, np.zeros((512, 511)), 1.)

    def test_refinement_shortlist(self):
        from unittest.mock import patch
        raw = np.full((32, 32, 3), 127, 'u1')
        pics = [np.full((512, 512, 3), 127, 'u1') for _ in range(4)]
        p = np.full((98, 2), [256., 360.])
        p[76], p[82] = [200, 360], [312, 360]
        p[60:68], p[68:76] = [192, 235], [320, 235]
        v = dict(start=1, parent=0, prior=[0], ids=[0, 1],
                 profiles=np.arange(4*9).reshape(4, 9),
                 diagnostics=[dict(eligible=True)]*4,
                 steps=[dict(mouth={}), dict(mouth={}), dict(mouth={})])
        calls = []
        def decode(pic):
            calls.append(pic)
            return pic
        edges = ~np.eye(3, dtype=bool)
        graph = (np.zeros((3, 9)), dict(edges=edges, diagnostics=v['diagnostics'][:3]))
        with patch.object(model.joint, 'locate', return_value=p), patch.object(model, 'measure'), \
                patch.object(model, 'graph', return_value=graph):
            a, _, result = model.refine(raw, pics, [p]*4, v, None, decode, lambda r, q: (q, {}))
        self.assertEqual([t['source'] for t in result['steps']], [1, 3])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(model.joint.CAMERA.contains(raw, q) for q in a))

    def test_exclusion(self):
        z = np.zeros((5, 9))
        z[:, 0] = range(5)
        edges = ~np.eye(5, dtype=bool)
        edges[2, 3] = edges[3, 2] = False
        info = dict(edges=edges, diagnostics=[dict(eligible=i != 4) for i in range(5)])
        self.assertEqual(model.choose(z, info, [0, 1], 2, 4), [0, 1, 3])
        with self.assertRaises(ValueError):
            model.choose(z, info, [2, 3], 4, 4)


@unittest.skipUnless(os.environ.get('PORTRAIT_SURFACE_DLL'), 'native solver required')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = model.Surface(os.environ['PORTRAIT_SURFACE_DLL'])

    def test_conditional_solution(self):
        rng = np.random.default_rng(732)
        for n, m in ((7, 30), (72, 32), (15, 15)):
            obs = rng.normal(0., 22., size=(n, m))
            obs[1] = obs[0]
            seeds = np.eye(n)[:4]
            z = obs-obs.mean(0)
            weights = self.solver.condition(obs, seeds, 6.)
            # Independent observation-space solution.
            y = np.linalg.solve(z.T@z+36.*(n-1)*np.eye(m), obs.T@seeds.T)
            expected = seeds-y.T@z.T
            np.testing.assert_allclose(weights, expected, atol=1.e-10)
            self.assertTrue(np.all(np.linalg.norm(weights@obs, axis=1) <=
                                   np.linalg.norm(seeds@obs, axis=1)+1.e-9))

    def test_complete_draw(self):
        rng = np.random.default_rng(27)
        q = rng.integers(20, 236, (512, 512, 3), 'u1')
        raw = model.joint.CAMERA.forward(q)
        t = np.zeros((32, 9))
        t[:, 0] = np.tile([8., 12., 13., 17.], 8)
        t[1::4, 6] = -1.
        t[:, 4] = np.tile([0., 7., 7., 15.], 8)
        t[:, 8] = np.tile([60., 22., 42., 45.], 8)
        bank = {'tags': t}
        points = np.zeros((98, 2))
        for k, (h, w, span, a, b) in enumerate(model.PARTS):
            bank['part'+str(k)] = rng.normal(size=(32, h, w)).astype('f2')
            center = np.array([[192, 235], [320, 235], [256, 360]])[k]
            points[a] = center - [span/2, 0.]
            points[b] = center + [span/2, 0.]
        points[88:96] = [256, 360]
        points[76:88] = [[256+56*np.cos(theta), 360+18*np.sin(theta)]
                         for theta in np.arange(12)*np.pi/6.+np.pi]
        points[88:96] = [[256+42*np.cos(theta), 360+10*np.sin(theta)]
                         for theta in np.arange(8)*np.pi/4.+np.pi]
        bank['lips'] = np.stack([model.lip_polygon(points)]*len(t))
        outputs = model.generate(raw, q, points, bank, self.solver)
        self.assertEqual(len(outputs), 24)
        for result, row in outputs:
            self.assertTrue(model.joint.CAMERA.contains(raw, result))
            for stats in row.values():
                self.assertLessEqual(stats['final'], stats['initial']+1.e-7)

    def test_flat(self):
        seeds = np.eye(16)[:1]
        np.testing.assert_allclose(self.solver.condition(np.ones((16, 4)), seeds, 1.), seeds)

    def test_invalid(self):
        for obs, seeds, noise in [(np.eye(3), np.eye(4), 1.), (np.eye(2), [[0., 0.]], 1.),
                                  (np.eye(2), np.eye(2), 0.), ([[np.nan], [0.]], np.eye(2), 1.)]:
            with self.assertRaises(ValueError):
                self.solver.condition(obs, seeds, noise)
