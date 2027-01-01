import unittest

import torch
from torch.nn import functional as F

from portrait_subpixel_943 import Subpixel, training_loss


class SubpixelTest(unittest.TestCase):
    def test_fine_replay(self):
        torch.manual_seed(943)
        net = Subpixel(8)
        y = torch.randn(2, 1, 32, 32)
        x = net(y, False)
        self.assertEqual(x.shape, (2, 5, 128, 128))
        torch.testing.assert_close(F.avg_pool2d(x, 4), y.expand(-1, 5, -1, -1))
        torch.testing.assert_close(x[:, 0], x[:, 1:].mean(1))

    def test_coarse_replay(self):
        net = Subpixel(8)
        y = torch.randn(1, 1, 16, 16)
        x = net(F.interpolate(y, scale_factor=2), True)
        torch.testing.assert_close(F.avg_pool2d(x, 8), y.expand(-1, 5, -1, -1))

    def test_gradients(self):
        net = Subpixel(8)
        a = net(torch.randn(1, 1, 32, 32), False)
        b = torch.randn_like(a[:, :1])
        loss = training_loss(a, b, .95)
        loss.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum()), 0.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Subpixel(8)(torch.rand(1, 1, 16, 16), False)
        with self.assertRaises(ValueError):
            training_loss(torch.zeros(1, 1, 16, 16), torch.zeros(1, 1, 16, 16), .95)
