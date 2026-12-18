import os
import unittest
from itertools import combinations

import numpy as np

import portrait_contour_lock as lock


def record(n):
    return dict(edges=~np.eye(n, dtype=bool), diagnostics=[dict(eligible=True) for _ in range(n)])


class Selection(unittest.TestCase):
    def test_coverage(self):
        z = np.zeros((6, 9))
        z[:, 4] = [0., 1., -1., .9, 1.5, -1.]
        info = record(6)
        info['diagnostics'][5]['eligible'] = False
        ids, loss = lock.choose(z, z[[1, 2]], info, [0], [7, 7, 8, 9, 10], 3)
        self.assertEqual(ids, [0, 2, 3])
        self.assertLess(loss[1], loss[0])
        info['edges'][0, 2] = info['edges'][2, 0] = False
        self.assertEqual(lock.choose(z, z[[1, 2]], info, [0], [7, 7, 8, 9, 10], 3)[0],
                         [0, 1])

    def test_exhaustive(self):
        rng = np.random.default_rng(733)
        for _ in range(12):
            info = record(9)
            edge = info['edges']
            for a, b in combinations(range(9), 2):
                if rng.random() < .2:
                    edge[a, b] = edge[b, a] = False
            x = rng.normal(size=(9, 9))
            t = rng.normal(size=(12, 9))
            ids, loss = lock.choose(x, t, info, [0], [i//2 for i in range(8)], 3)
            d = np.mean(
                ((x[:, None]-t)*[1., 1., 1., 1., 1., 1., .65, .35, .45])**2, 2)
            costs = []
            for n in range(4):
                for group in combinations(range(1, 9), n):
                    if len({(i-1)//2 for i in group}) != n:
                        continue
                    option = [0, *group]
                    if all(edge[i, j] for i, j in combinations(option, 2)):
                        e = d[option].min(0)
                        costs.append(.6*e.mean()+.4*e.max())
            self.assertAlmostEqual(min(costs), loss[1])
            self.assertTrue(all(edge[i, j] for i, j in combinations(ids, 2)))

    def test_no_targets_or_bad_gallery(self):
        z = np.zeros((2, 9))
        for fixed in ([], [1], [0, 0]):
            with self.assertRaises(ValueError):
                lock.choose(z, z, record(2), fixed, [1], 1)
        with self.assertRaises(ValueError):
            lock.choose(z, z[:0], record(2), [0], [1], 1)


@unittest.skipUnless(os.environ.get('PORTRAIT_LOCK_DLL'), 'native contour solver required')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = lock.ContourLock(os.environ['PORTRAIT_LOCK_DLL'])
        cls.p = np.zeros((98, 2))
        for a, size, x, y, width, height in ((60, 8, 190, 224, 24, 8), (68, 8, 322, 224, 24, 8),
                                             (76, 12, 256, 360, 58, 20), (88, 8, 256, 360, 52, 12)):
            angle = np.arange(size)*2*np.pi/size
            cls.p[a:a+size] = np.stack([x+width*np.cos(angle), y+height*np.sin(angle)], 1)
        cls.ident = np.indices((320, 288))[::-1].transpose(1, 2, 0)+112

    def test_stationary(self):
        grid, stats = self.solver.grid(self.p, self.p, 1., 1.)
        np.testing.assert_array_equal(grid, self.ident)
        np.testing.assert_allclose(stats[:, :2], 0.)
        src = self.p.copy()
        src[76:, 0] += 2.
        grid, stats = self.solver.grid(self.p, src, 1., 1.)
        np.testing.assert_array_equal(grid[:160], self.ident[:160])
        # Backward sampling requires the target location to read the
        # displaced source, even for a nearly flat lip.
        self.assertGreater(grid[360-112, 314-112, 0], 315.)
        np.testing.assert_array_equal(self.solver.grid(self.p, src, 1., 0.)[0], self.ident)

    def test_closed_and_adversarial(self):
        target = self.p.copy()
        target[88:96] = [256., 350.]
        src = target + np.random.default_rng(42).normal(0., 24., target.shape)
        grid, stats = self.solver.grid(target, src, 1.5, 1.6)
        disp = grid-self.ident
        self.assertLess(np.linalg.norm(disp, axis=2).max(), 6.001)
        dx, dy = np.diff(disp, axis=1), np.diff(disp, axis=0)
        for a in (dx[:-1], dx[1:]):
            for b in (dy[:, :-1], dy[:, 1:]):
                jac = np.stack([a, b], axis=3)
                self.assertLess(np.linalg.svd(jac, compute_uv=False).max(), .271)
                self.assertGreater(np.linalg.det(jac+np.eye(2)).min(), .53)
        self.assertTrue(np.isfinite(stats).all())
        np.testing.assert_array_equal(disp[:9], 0.)

    def test_one_observation(self):
        rng = np.random.default_rng(733)
        q = rng.integers(30, 221, (512, 512, 3), 'u1')
        raw = lock.joint.CAMERA.forward(q)
        direct = lock.joint.CAMERA.project_smooth(raw, 255-q)
        points = self.p.copy()
        points[76:, 1] += 4.
        variants = list(lock.propose(raw, direct, points, q, self.p,
                                     {'eyes': {}, 'mouth': {}}, self.solver))
        self.assertEqual([m for m, _, _ in variants], ['contour', 'lips'])
        for mode, img, stats in variants:
            self.assertTrue(lock.joint.CAMERA.contains(raw, img))
            np.testing.assert_array_equal(img[:112], q[:112])

    def test_malformed(self):
        for p in (self.p[:96], np.full((98, 2), np.nan), self.p+2048.):
            with self.assertRaises(ValueError):
                self.solver.grid(p, self.p, .5, 1.)
        with self.assertRaises(ValueError):
            self.solver.grid(self.p, self.p, 2., 1.)
