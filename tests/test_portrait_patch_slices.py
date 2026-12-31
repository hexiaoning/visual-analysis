import unittest

import numpy as np

from portrait_patch_slices import assemble, patches, sliced_loss, synchronize


class PatchTests(unittest.TestCase):
    def test_unordered_gradient(self):
        rng = np.random.default_rng(159)
        x, y = rng.normal(size=(2, 5, 4, 3))
        directions = rng.normal(size=(3, 7))
        loss, g = sliced_loss(x, y, directions)
        order = [3, 1, 0, 2]
        other, grad = sliced_loss(x[:, order], y[:, ::-1], directions)
        self.assertAlmostEqual(loss, other)
        np.testing.assert_allclose(g[:, order], grad)
        h = rng.normal(size=x.shape)
        def f(t):
            return sliced_loss(x+t*h, y, directions)[0]
        self.assertAlmostEqual((f(1e-6)-f(-1e-6))/2e-6, (g*h).sum(), places=6)

    def test_grid(self):
        field = np.random.default_rng(7).normal(size=(4, 192, 192)).astype('f')
        padded = np.pad(field, ((0, 0), (3, 3), (3, 3)), mode='reflect')
        windows = np.lib.stride_tricks.sliding_window_view(padded, (12, 12), axis=(1, 2))
        blocks = windows[:, ::6, ::6].transpose(1, 2, 0, 3, 4).copy()
        np.testing.assert_allclose(assemble(blocks), field, atol=1e-6)
        blocks[::2] = blocks[::2, :, ::-1].copy()
        aligned, trace = synchronize(blocks)
        self.assertTrue(np.all(np.diff(trace) >= -1e-5))
        np.testing.assert_array_equal(np.sort(aligned, axis=2), np.sort(blocks, axis=2))
        np.testing.assert_allclose(assemble(aligned).mean(0), field.mean(0), atol=1e-6)

    def test_input(self):
        gray = np.zeros((192, 192), dtype='f')
        x, labels = patches(gray, np.stack([gray]*4))
        self.assertEqual(x.shape, (1024, 117))
        self.assertEqual(labels.shape, (1024, 4, 36))
        self.assertTrue(np.isfinite(x).all())
        with self.assertRaises(ValueError):
            patches(gray[:-1])
