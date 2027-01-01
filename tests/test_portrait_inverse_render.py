import unittest

import numpy as np
import torch

from portrait_inverse_render import fit, render, smoothness


class InverseRenderTest(unittest.TestCase):
    def test_center_and_reversal(self):
        torch.manual_seed(14)
        src = torch.rand(2, 1, 32, 32)
        zero = torch.zeros(2, 2, 4, 4)
        vel = torch.randn_like(zero)*20.
        bend = torch.randn_like(zero)*5.
        a, b = render(src, zero, vel, bend)
        c, d = render(src, zero, -vel, bend)
        torch.testing.assert_close(a, src)
        torch.testing.assert_close(c, src)
        torch.testing.assert_close(b, d)
        self.assertGreater(float((a-b).abs().mean()), .01)
        self.assertEqual(float(smoothness(zero)), 0.)
        with self.assertRaises(ValueError):
            render(src, zero, vel, bend, 4)

    def test_gradients(self):
        torch.manual_seed(16)
        src = torch.rand(2, 1, 40, 40)
        params = [torch.randn(2, 2, s, s, requires_grad=True) for s in (12, 5, 5)]
        _, replay = render(src, *params)
        replay.square().mean().backward()
        for p in params:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_flat_observation(self):
        a = np.full((3, 512, 512, 3), 121, np.uint8)
        center, replay, losses = fit(a, (1, 1))
        np.testing.assert_array_equal(center, a[:2])
        np.testing.assert_array_equal(replay, a[:2])
        self.assertEqual(len(losses), 2)
        with self.assertRaises(ValueError):
            fit(a[:1])
