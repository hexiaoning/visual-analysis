import unittest

import numpy as np

import portrait_gradient_quilt as quilt


class GradientTests(unittest.TestCase):
    def test_neumann_normal_equations(self):
        rng = np.random.default_rng(368)
        dx, dy = rng.normal(size=(2, 18, 24)).astype('f')
        p = quilt._reconstruct(dx, dy, .13)
        x, y = quilt._differences(p)
        grad = .13*p
        grad[:, 1:] += (x-dx)[:, :-1]
        grad[:, :-1] -= (x-dx)[:, :-1]
        grad[1:] += (y-dy)[:-1]
        grad[:-1] -= (y-dy)[:-1]
        np.testing.assert_allclose(grad, 0., atol=6.e-6)
        self.assertAlmostEqual(float(p.mean()), 0., places=5)

    def test_constant_and_boundaries(self):
        a = np.ones((16, 12), np.float32)
        dx, dy = quilt._differences(a)
        dx[:, -1] = 9999.
        dy[-1] = -1.e3
        np.testing.assert_array_equal(quilt._reconstruct(dx, dy), np.zeros_like(a))
        for f in [dx[:-1], dx*np.nan]:
            with self.assertRaises(ValueError):
                quilt._reconstruct(f, dy)
        with self.assertRaises(ValueError):
            quilt._reconstruct(dx, dy, 0.)

    def test_patch_orientation(self):
        h, w = quilt.GRID
        tile = np.arange(32*32, dtype='f').reshape(32, 32)
        fields = tile+np.arange(h*w, dtype='f')[:, None, None]*1.e3
        weights = np.zeros_like(tile)
        weights[16:, :16] = 1.
        a = quilt._stitch(fields, weights)
        self.assertEqual(a.shape, (320, 288))
        self.assertFalse(a[:16].any() or a[:, -16:].any())
        np.testing.assert_equal(a[-16:, -32:-16], fields[-1, 16:, :16])

    def test_joint_trajectory(self):
        rng = np.random.default_rng(742)
        states = rng.uniform(1., 6., size=(5, 6))
        residuals = rng.normal(size=(27, 6))*quilt.joint.SCALES
        valid = [0, 1, 4]
        requests, core = quilt.plans(states, valid, residuals)
        self.assertEqual(len(requests), 16)
        self.assertEqual(core.shape, (81, 6))
        for i, d, target in requests:
            self.assertIn(i, valid)
            self.assertTrue(np.all(abs(d) <= [8, 11, 16, 26, 12, 13]))
            self.assertGreaterEqual(min(target[0], target[4]), 0.)
        with self.assertRaises(ValueError):
            quilt.plans(states, valid, residuals, count=0)


class BankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(25)
        cls.crops = rng.integers(0, 256, (32, 384, 352), dtype='u1')
        cls.low = rng.uniform(40., 210., (32, 24, 22)).astype('f')
        cls.guide = rng.integers(0, 256, (512, 512, 3), dtype='u1')
        cls.raw = quilt.joint.CAMERA.forward(cls.guide)
        cls.bank = quilt.Bank(cls.crops, cls.low)
        cls.index = cls.bank.index(cls.raw)

    def test_one_offset_per_donor(self):
        ids = self.index.ids
        self.assertEqual(ids.shape, (323, 32, 3))
        np.testing.assert_equal(np.sort(ids[:, :, 0], axis=1), np.tile(np.arange(32), (323, 1)))
        self.assertTrue(np.all(ids[:, :, 1:] >= 16))
        self.assertTrue(np.all(ids[:, :, 1:]+32 <= [368, 336]))

    def test_matched_location(self):
        low = self.low.copy()
        y = np.asarray(self.raw[:, :, 0], dtype='f')
        low[7] = y[5:29, 5:27]
        idx, _ = quilt._search(self.crops, low, y)
        np.testing.assert_equal(idx[0, 0], [7, 32, 32])
        np.testing.assert_equal(idx[-1, 0], [7, 320, 288])

    def test_seeds_and_replay(self):
        a, info = self.index.render(self.guide, 85)
        b, _ = self.index.render(self.guide, 85)
        c, _ = self.index.render(self.guide, 91)
        self.assertGreater(info['rms'], 0.)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        for q in (a, c):
            self.assertTrue(quilt.joint.CAMERA.contains(self.raw, q))
            np.testing.assert_equal(q[:128], self.guide[:128])
            np.testing.assert_equal(q[:, 384:], self.guide[:, 384:])

    def test_rejected_inputs(self):
        for low in (self.low[:10], self.low*np.nan, self.low-300):
            with self.assertRaises(ValueError):
                quilt.Bank(self.crops, low)
        with self.assertRaises(ValueError):
            self.index.render(np.zeros_like(self.guide), 2)
        with self.assertRaises(ValueError):
            self.bank.index(self.raw.astype(float))
