import unittest
import cv2
import numpy as np

from portrait_edge_kernel_1102 import pool, generate, profiles, reconstruct, recover


class EdgeKernel(unittest.TestCase):
    def test_flat(self):
        x = np.full((512, 512, 3), 82, 'uint8')
        z, info = generate(x, np.ones(x.shape[:2]))
        self.assertEqual(z.shape, (8, 512, 512, 3))
        self.assertTrue(np.all(z == 82))
        self.assertEqual([d['edges'] for d in info], [0, 0])

    def test_projection(self):
        y = np.zeros((96, 96), 'f')
        y[:, 48:] = 160
        n, p = profiles(cv2.GaussianBlur(y, (0, 0), 2.), np.ones_like(y))
        self.assertGreater(len(p), 6)
        self.assertTrue(np.allclose(n, [1, 0]))
        self.assertTrue(np.allclose(p.sum(1), 1., atol=.001))

    def test_axis(self):
        t = np.arange(24)*np.pi/12
        n = np.stack([np.cos(t), np.sin(t)], 1)
        width = np.sqrt(1+8*n[:, :1]**2)
        hist = np.exp(-.5*(np.arange(-12, 13)/width)**2)
        k = reconstruct(n, hist/hist.sum(1, keepdims=True))
        self.assertTrue(np.all(k >= 0))
        self.assertAlmostEqual(k.sum(), 1.)
        v, u = np.mgrid[-9:10, -9:10]
        self.assertGreater((k*u*u).sum(), 4*(k*v*v).sum())

    def test_recovery(self):
        k = reconstruct([], [])
        x = np.zeros((81, 83), 'f')
        x[22:62, 30:53] = 160
        y = cv2.filter2D(x, -1, k)
        z = y+recover(y, k, .022)
        self.assertLess(np.linalg.norm(z-x), np.linalg.norm(y-x))

    def test_support(self):
        raw = np.random.default_rng(13).integers(0, 256, (512, 512, 3), 'uint8')
        valid = np.ones(raw.shape[:2])
        valid[:140] = 0
        z, _ = generate(raw, valid)
        self.assertTrue(np.all(z[:, :140] == raw[:140]))
        self.assertLessEqual(np.max(abs(z.astype(int)-raw)), 42)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            generate(np.zeros((512, 512, 3), 'uint8'), np.full((512, 512), np.nan))

    def test_pool(self):
        n = np.eye(2)
        hist = np.eye(25)[[9, 16]]
        directions, p = pool(n, hist, (n, hist))
        np.testing.assert_array_equal(directions, np.vstack([n, n]))
        np.testing.assert_allclose(p.sum(1), 1.)
        np.testing.assert_allclose(p@np.arange(-12, 13), [-3, 4, -1.5, 2])

    def test_shared_full_scale(self):
        raw = np.random.default_rng(98).integers(0, 256, (512, 512, 3), 'uint8')
        valid = np.ones(raw.shape[:2])
        a, _ = generate(raw, valid)
        b, _ = generate(raw, valid, multiscale=True)
        np.testing.assert_array_equal(a[4:], b[4:])