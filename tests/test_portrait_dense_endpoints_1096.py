import unittest
import cv2
import numpy as np

from portrait_dense_endpoints_1096 import constrain, generate, integrate, limit, solve, system


class DenseEndpointsTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.valid = np.ones((512, 512), 'f')
        y, x = np.indices((512, 512), dtype='f')
        self.grid = np.stack([x, y], 2)
        self.image = np.uint8(128+50*np.sin(x/4)+40*np.cos(y/6))
        self.seed = np.tile(np.float32([5., 0.]), (4, 1))

    def test_known_motion(self):
        obs = np.mean([cv2.remap(self.image, self.grid+np.float32([j, 0]), None,
                                 cv2.INTER_LINEAR) for j in range(-7, 8, 2)], 0)
        (offset, v), losses = solve(np.uint8(obs), self.image, self.valid, self.seed)
        self.assertLess(min(losses), losses[0]*.4)
        self.assertGreater(np.median(v[215:390, 160:350, 0]), 9.)
        self.assertLess(np.linalg.norm(offset, axis=2).max(), 5.001)
        self.assertLess(np.linalg.norm(v, axis=2).max(), 24.001)

    def test_time_reversal(self):
        t = np.random.default_rng(96).normal(size=(40, 40, 3)).astype('f')
        v = t[..., 1:]*4
        x, a, b = integrate(t, self.grid[:40, :40], v)
        y, c, d = integrate(t, self.grid[:40, :40], -v)
        for p, q in ((x, y), (a, c), (b, -d)):
            np.testing.assert_allclose(p, q, atol=1.e-6)

    def test_normal_equations(self):
        jac = np.ones((9, 9, 2), 'f')
        jac[..., 1] = 0.
        delta = system(np.full((9, 9), 4., 'f'), jac, np.ones((9, 9), 'f'), 3, 1.)
        np.testing.assert_allclose(delta[..., 0], 2.)
        np.testing.assert_allclose(delta[..., 1], 0.)
        np.testing.assert_allclose(limit(delta, 1.)[..., 0], 1.)

    def test_invalid_support(self):
        self.valid[:, :220] = 0.
        color = np.repeat(self.image[..., None], 3, axis=2)
        bank = np.ones((8, 40), 'f')
        images, losses = generate(color, color, self.valid, bank)
        self.assertEqual(images.shape, (9, 512, 512, 3))
        self.assertTrue(np.isfinite(losses).all())
        self.assertFalse((images[:, :, :220] != color[:, :220]).any())

    def test_bad_seed(self):
        self.seed[0, 1] = np.nan
        with self.assertRaises(ValueError):
            solve(self.image, self.image, self.valid, self.seed)

    def test_bound(self):
        self.valid[:, :120] = 0.
        u, v = constrain(self.grid*.05, self.grid*2, self.valid)
        for t in (-.375, -.125, .125, .375):
            f = u+t*v
            self.assertFalse(f[:, :120].any())
            for i in (0, 1):
                self.assertLessEqual(np.linalg.norm(np.diff(f, axis=i), axis=2).max(), .18001)
        with self.assertRaises(ValueError):
            constrain(u, v, self.valid, 1.)

    def test_empty(self):
        (u, v), losses = solve(self.image, self.image, self.valid*0., self.seed)
        self.assertFalse(np.any(u) or np.any(v) or any(losses))