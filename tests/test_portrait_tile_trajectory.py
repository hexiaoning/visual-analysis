import unittest

import numpy as np
from portrait_tile_trajectory import analyze, describe, infer, patches, render, tracks, transform


class LocalTrajectoryTest(unittest.TestCase):
    def test_grid(self):
        y = np.zeros((448, 448), np.uint8)
        self.assertEqual(patches(y).shape, (225, 64, 64))
        with self.assertRaises(ValueError):
            patches(y[1:])
        with self.assertRaises(ValueError):
            tracks(y, np.stack([y]*3))
        f = np.zeros((15, 15, 4, 2), 'f')
        f[..., 0] = 2
        m = np.array([[0., -2., 32.], [2., 0., 4.]])
        out = transform(f, m)
        self.assertEqual(out.shape, (17, 17, 4, 2))
        self.assertTrue(np.all(out[..., 0] == 0))
        self.assertTrue(np.all(out[..., 1] == 4))

    def test_reversed_training_labels(self):
        y = np.random.default_rng(4).normal(size=(64, 64))
        features = describe(analyze(patches(y)))
        labels = np.zeros((9, 4, 2), 'f')
        labels[:, :, 0] = [-3, -1, 1, 3]
        labels[::2] = labels[::2, ::-1].copy()
        a, b = infer(y, features, labels, neighbors=9)
        self.assertTrue(np.all(a[..., 0, 0] == -3))
        np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            infer(y, features, labels[:, :-1], 9)

    def test_global_and_local_motion(self):
        y = np.random.default_rng(1).normal(128, 16, size=(512, 512))
        field = np.zeros((17, 17, 4, 2), 'f')
        for z in render(y, field):
            np.testing.assert_allclose(z, 0, atol=1.e-4)
        field[..., 0] = [-3, -1, 1, 3]
        a = list(render(y, field))
        for z in a[1:]:
            np.testing.assert_allclose(z, a[0], atol=1.e-4)
        field[6:8, 6:8, :, 0] *= 2
        b = list(render(y, field))
        self.assertGreater(np.std((b[1]-b[4])[190:225, 190:225]), 1.)
        np.testing.assert_allclose(b[1][320:], b[4][320:], atol=1.e-4)
        c = list(render(y, field[:, :, ::-1]))
        np.testing.assert_allclose(b[1], c[4], atol=1.e-3)
        with self.assertRaises(ValueError):
            list(render(y, field[..., :1]))
