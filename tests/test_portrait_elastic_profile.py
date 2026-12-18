import os
import unittest
import numpy as np

import portrait_elastic_profile as profile


def marks():
    points = np.zeros((98, 2))
    for a, size, x, y, width, height in ((60, 8, 192, 224, 24, 10), (68, 8, 320, 224, 24, 10),
                                         (76, 12, 256, 360, 58, 20), (88, 8, 256, 360, 52, 12)):
        angle = np.pi+np.arange(size)*2*np.pi/size
        points[a:a+size] = np.stack([x+width*np.cos(angle), y+height*np.sin(angle)], 1)
    points[33:51, 0] = np.r_[np.arange(156, 228, 8), np.arange(284, 356, 8)]
    points[33:51, 1] = 192
    points[55:60] = np.c_[np.linspace(224, 288, 5), [280, 284, 291, 284, 280]]
    return points


class Profile(unittest.TestCase):
    def test_independent_normalized_axes(self):
        p = marks()
        s = profile.basis(p)
        self.assertEqual(s.shape, (6, 37, 33, 2))
        self.assertFalse(s[:, [0, -1]].any() or s[:, :, [0, -1]].any())
        a = profile.interpolation(p)
        before = profile.joint.measurements(p)
        for k, grid in enumerate(s):
            q = p+a@grid[1:-1, 1:-1].reshape(-1, 2)
            np.testing.assert_allclose(profile.joint.measurements(q)-before, np.eye(6)[k], atol=.025)

    def test_rotation_and_scale(self):
        angle = .16
        p = marks()-256
        c, s = np.cos(angle), np.sin(angle)
        p = 256+.93*(p@np.array([[c, s], [-s, c]]))
        delta = np.array([1., 0., -2., 2., -1., 1.])
        grid = np.einsum('k,kijc->ijc', delta, profile.basis(p))
        q = p+profile.interpolation(p)@grid[1:-1, 1:-1].reshape(-1, 2)
        np.testing.assert_allclose(profile.joint.measurements(q)-profile.joint.measurements(p),
                                   delta, atol=.035)

    def test_collapsed_contours(self):
        p = marks()
        p[88:96] = [256., 360.]
        s = profile.basis(p)
        self.assertTrue(np.isfinite(s).all())
        np.testing.assert_allclose(s[4], 0., atol=1.e-6)

    def test_no_ineligible_parent(self):
        poses = np.stack([np.zeros(6), np.ones(6), np.full(6, 10)])
        moves = list(profile.moves(poses, [0, 1]))
        self.assertEqual(len(moves), 12)
        for i, k, d in moves:
            self.assertIn(i, (0, 1))
            self.assertEqual(abs(d[k]), profile.AMPLITUDE[k])
            self.assertEqual(np.count_nonzero(d), 1)


@unittest.skipUnless(os.getenv('PORTRAIT_ELASTIC_DLL'), 'compiled profile inverter required')
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = profile.Inverter(os.environ['PORTRAIT_ELASTIC_DLL'])
        cls.zero = np.zeros((37, 33, 2))
        cls.identity = np.indices((320, 288))[::-1].transpose(1, 2, 0)+112

    def test_stationary_and_inverse(self):
        grid, r = self.op.grid(self.zero)
        np.testing.assert_array_equal(grid, self.identity)
        np.testing.assert_array_equal(r, [1., 0., 0., 0.])
        f = self.zero.copy()
        f[6:21, 6:22, 0] = 2.
        grid, r = self.op.grid(f)
        np.testing.assert_allclose(grid[115, 115], [225., 227.])
        self.assertAlmostEqual(r[2], np.sqrt(2.)/4)

    def test_contract_and_inverse_residual(self):
        f = self.zero.copy()
        f[1:-1, 1:-1] = np.random.default_rng(15).normal(0., 30., (35, 31, 2))
        grid, r = self.op.grid(f)
        self.assertLessEqual(r[2], .420001)
        self.assertLessEqual(r[1], 11.0001)
        self.assertLessEqual(r[3], .0001)
        xy = grid[::16, ::16].reshape(-1, 2).astype(float)
        sampled = profile.interpolation(xy)@f[1:-1, 1:-1].reshape(-1, 2)
        np.testing.assert_allclose(xy+r[0]*sampled, self.identity[::16, ::16].reshape(-1, 2), atol=.0001)

    def test_reject_bad_fields(self):
        for limit in [0., np.nan, .51]:
            with self.assertRaises(ValueError):
                self.op.grid(self.zero, limit)
        for field in (self.zero[:, :-1], self.zero+1., self.zero+np.nan):
            with self.assertRaises(ValueError):
                self.op.grid(field)

    def test_camera(self):
        q = np.random.default_rng(74).integers(0, 256, (512, 512, 3), dtype='u1')
        raw = ((q.astype(int).reshape(32, 16, 32, 16, 3).sum((1, 3))+128)//256).astype('u1')
        for weighted in (False, True):
            pic, _ = profile.render(raw, q, profile.basis(marks()), profile.AMPLITUDE,
                                    self.op, weighted=weighted)
            self.assertTrue(profile.joint.CAMERA.contains(raw, pic))
            self.assertFalse(np.array_equal(pic, q))
            np.testing.assert_array_equal(pic[:128], q[:128])
