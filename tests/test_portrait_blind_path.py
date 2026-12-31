import unittest

import cv2
import numpy as np

from portrait_blind_path import edge_path, fit, render, replay


class BlindPathTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.indices((256, 256), dtype='f')[::-1].transpose(1, 2, 0).copy()
        self.flat = np.full((256, 256), 75, 'f')
        self.path = np.full_like(self.grid, [8., -3.])

    def test_flat(self):
        np.testing.assert_array_equal(edge_path(self.flat), 0.)
        latent, path = fit(self.flat, self.path)
        np.testing.assert_array_equal(latent, self.flat)
        np.testing.assert_array_equal(path, self.path)

    def test_axis(self):
        texture = np.random.default_rng(71).uniform(0., 255., self.flat.shape).astype('f')
        for j in (0, 1):
            y = cv2.GaussianBlur(texture, (0, 0), 4. if j == 0 else .75,
                                 sigmaY=4. if j == 1 else .75)
            field = edge_path(y)
            span = np.median(np.abs(field), axis=(0, 1))
            self.assertGreater(span[j], 3.*span[1-j])

    def test_reversal(self):
        y = np.random.default_rng(12).uniform(0., 255., self.flat.shape).astype('f')
        a, b = replay(y, self.grid, self.path)
        c, d = replay(y, self.grid, -self.path)
        np.testing.assert_allclose(a, c, atol=.0001)
        np.testing.assert_allclose(b, -d, atol=.0001)

    def test_fit(self):
        y = np.where(self.grid[:, :, 0] < 128., 64., 192.).astype('f')
        obs = replay(y, self.grid, self.path)[0]
        estimate, path = fit(obs, self.path)
        err = replay(estimate, self.grid, path)[0]-obs
        initial = replay(obs, self.grid, self.path)[0]-obs
        self.assertLess(np.linalg.norm(err), np.linalg.norm(initial))

    def test_validation(self):
        with self.assertRaises(ValueError):
            edge_path(self.flat.astype('d'))
        with self.assertRaises(ValueError):
            fit(self.flat, self.path*np.nan)
        with self.assertRaises(ValueError):
            render(np.zeros((512, 512, 3), np.uint8), 0.)