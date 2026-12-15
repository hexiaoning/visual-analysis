import unittest

import numpy as np

from portrait_context_pair import example, fit, inputs, predict, trajectories
from portrait_spatial_context import local_estimates, regional_kernels


class PortraitContextTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(593)
        self.src = self.rng.integers(0, 256, (32, 34, 3), dtype=np.uint8)
        self.k = np.ones((3, 3), dtype=float) / 9.
        self.motion = next(trajectories(self.src.shape[:2], bytes(32)))

    def test_feature_shape_and_constant_targets(self):
        for conditional in (False, True):
            example_values = example(self.src, self.k, np.random.default_rng(3), conditional=conditional)
            self.assertEqual(example_values.dtype, np.float32)
            self.assertTrue(np.isfinite(example_values).all())
            self.assertEqual(example_values.shape, (32, 34, 40 if conditional else 25))
            # Use a constant input where both endpoints and the inverse are exact.
            constant = example(np.full_like(self.src, 117), self.k, self.rng, conditional=conditional)
            np.testing.assert_allclose(constant[:, :, -6:], 0., atol=1.e-5)

    def test_numpy_proposals_match_reflected_torch_convolutions(self):
        import torch
        from torch.nn import functional as f
        for state in (None, self.motion):
            center, norm, features = inputs(self.src, self.k, state)
            values = torch.from_numpy(features.transpose(2, 0, 1)[None])
            weights = []
            for index, width in enumerate((7, 6)):
                w = self.rng.normal(0, .05, (width, values.shape[1], 3, 3)).astype(np.float32)
                b = self.rng.normal(0, .01, width).astype(np.float32)
                weights.append((w, b))
                values = f.conv2d(f.pad(values, (1, 1, 1, 1), mode="reflect"),
                                  torch.from_numpy(w), torch.from_numpy(b))
                if not index:
                    values = f.leaky_relu(values, .15)
            expected = values[0].numpy().reshape(2, 3, *self.src.shape[:2]).transpose(0, 2, 3, 1)
            np.testing.assert_allclose(predict(self.src, self.k, weights, state),
                                       center + norm * expected, atol=1.e-4, rtol=1.e-5)

    def test_fit_seed_and_motion_shape(self):
        import torch
        torch_state = torch.random.get_rng_state().clone()
        first = fit([self.src], [self.k], steps=1, conditional=True)
        second = fit([self.src], [self.k], steps=1, conditional=True)
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        np.testing.assert_array_equal(first[0][0], second[0][0])
        self.assertEqual(predict(self.src, self.k, first, self.motion).shape, (2, *self.src.shape))
        with self.assertRaises(ValueError):
            predict(self.src, self.k, first)
        with self.assertRaises(ValueError):
            fit([self.src], [self.k * 0], steps=1)
        with self.assertRaises(ValueError):
            fit([self.src], [self.k], steps=0)

    def test_motion_library_depends_only_on_digest_and_size(self):
        a, b = [list(trajectories((17, 25), bytes([i]) * 32)) for i in range(2)]
        self.assertEqual(len(a), 24)
        self.assertEqual(a[0][0].shape, (17, 25, 2))
        np.testing.assert_array_equal(a[15][0], b[15][0])
        self.assertFalse(np.array_equal(a[16][0], b[16][0]))

    def test_spatial_blend_and_constant_camera(self):
        taps = np.stack([self.k * i for i in range(1, 5)])
        grid = list(regional_kernels(taps, self.src.shape[:2], count=4))
        np.testing.assert_allclose(sum(w for _, w in grid), 1., atol=2.e-6)
        for k, blend in grid:
            self.assertGreaterEqual(float(blend.min()), 0.)
            np.testing.assert_allclose(k, self.k)
        weights = [(np.zeros((6, 19, 3, 3), np.float32), np.ones(6, np.float32))]
        np.testing.assert_allclose(local_estimates(self.src, taps, weights, count=3),
                                   predict(self.src, self.k, weights), atol=1.e-4, rtol=1.e-5)
        with self.assertRaises(ValueError):
            list(regional_kernels(taps[:3], (32, 34)))
        with self.assertRaises(ValueError):
            list(regional_kernels(taps, (32, 34), count=1))

    def test_mixed_position_matches_direct_camera(self):
        taps = self.rng.random((4, 3, 3))
        taps /= taps.sum(axis=(1, 2), keepdims=True)
        shape = (32, 34)
        grid = list(regional_kernels(taps, shape, count=5))
        y, x = 16, 14
        v, u = y/(shape[0]-1), x/(shape[1]-1)
        expected = ((1-v)*(1-u)*taps[0] + (1-v)*u*taps[1]
                    + v*(1-u)*taps[2] + v*u*taps[3])
        actual = sum(float(w[y, x, 0]) * k for k, w in grid)
        np.testing.assert_allclose(actual, expected, atol=1.e-6)
