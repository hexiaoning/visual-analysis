import unittest

import numpy as np
import torch

from portrait_fit_shutter_1019 import batch, integrate, endpoints, loss, network


class ShutterTraining(unittest.TestCase):
    def test_reversibility(self):
        frames = torch.rand(3, 4, 32, 36)
        shift = torch.tensor([[1., 2.], [-4., .5], [0., 0.]])
        result = integrate(frames, shift)
        torch.testing.assert_close(result, integrate(frames.flip(1), -shift))
        torch.testing.assert_close(result[2, 0], frames[2].mean(0), atol=2.e-6, rtol=1.e-5)
        with self.assertRaises(ValueError):
            integrate(frames[:, :2], shift)

    def test_direction(self):
        frames = torch.zeros(1, 4, 33, 33)
        frames[0, 0, 16, 16] = 4.
        y = integrate(frames, torch.tensor([[3., -2.]]))
        self.assertEqual(y[0, 0, 18, 13].item(), 1.)

    def test_batch_and_derivatives(self):
        rng = np.random.default_rng(77)
        data = rng.integers(0, 255, (3, 5, 512, 512), dtype='uint8')
        flow = torch.randn(3, 2, 512, 512)
        net = network()
        for synthetic in (True, False):
            x, d, target = batch(data, flow, rng, synthetic)
            self.assertEqual(target.shape, (8, 2, 64, 64))
            a = endpoints(net, x, d)
            torch.testing.assert_close(a.flip(1), endpoints(net, x, -d))
            cost = loss(a, target)
            cost.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))