import unittest
import torch

from portrait_fit_local_teacher_1020 import network, objective


class LocalFit(unittest.TestCase):
    def test_order_and_gradients(self):
        x = torch.randn(2, 56, 32, 32)
        t = torch.randn(2, 4, 2, 32, 32)
        net = network()
        y = net(x)
        cost = objective(y, t)
        torch.testing.assert_close(cost, objective(y, t.flip(1)))
        cost.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_extrapolated_pixels_ignored(self):
        y = torch.randn(1, 4, 8, 8)
        t = torch.randn(1, 4, 2, 8, 8)
        valid = torch.ones(1, 1, 8, 8)
        valid[..., :3] = 0
        loss = objective(y, t, valid)
        t[..., :3] *= -1000
        torch.testing.assert_close(loss, objective(y, t, valid))
        self.assertEqual(objective(y, t, torch.zeros_like(valid)).item(), 0.)