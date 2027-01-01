import unittest

import numpy as np
import torch

from portrait_photometric_motion import affine_light, fit


class LightingTests(unittest.TestCase):
    def test_bias(self):
        x = torch.rand(2, 3, 96, 96)*.6
        gain, bias = affine_light(x, x+.15, 12)
        torch.testing.assert_close(gain*x+bias, x+.15)
        with self.assertRaises(ValueError):
            affine_light(x, x[0], 12)

    def test_bounds(self):
        x = torch.ones(2, 1, 32, 32)
        gain, bias = affine_light(x, torch.zeros_like(x), 8)
        self.assertTrue(bool((gain == 1).all()))
        self.assertTrue(bool((bias >= -.3).all()))

    def test_corrected_replay(self):
        imgs = np.full((3, 512, 512, 3), 98, np.uint8)
        imgs[2] += 35
        center, replay, candidate, corrected, losses = fit(imgs, (1, 1))
        np.testing.assert_array_equal(center, imgs[:2])
        np.testing.assert_array_equal(replay, center)
        np.testing.assert_array_equal(corrected, candidate)
        np.testing.assert_allclose(corrected.astype(float), 133., atol=1.)
        self.assertTrue(np.isfinite(losses).all())
        with self.assertRaises(ValueError):
            fit(imgs, (0, 1))
