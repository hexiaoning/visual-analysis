import unittest

import torch

from portrait_wide_shutter import WideShutter, loss


class WideShutterTest(unittest.TestCase):
    def test_constant_and_brightness(self):
        torch.manual_seed(17)
        net = WideShutter()
        x = torch.full((1, 1, 64, 64), 180.)
        y = net(x)
        self.assertEqual(tuple(y.shape), (1, 5, 64, 64))
        torch.testing.assert_close(y, x.expand_as(y), atol=.0001, rtol=0.)
        z = torch.rand_like(x)*100
        torch.testing.assert_close(net(z+25), net(z)+25, atol=.0001, rtol=0.)

    def test_offsets(self):
        net = WideShutter()
        x = torch.zeros((1, 1, 48, 48))
        x[0, 0, 24, 24] = 1.
        response = net.responses(x, net.wide, 12)
        self.assertEqual(int(response[0, 0].count_nonzero()), 81)
        self.assertTrue(response[0, 0, 12, 36] != 0)
        self.assertFalse(response[0, 0, 12, 35] != 0)

    def test_objective(self):
        net = WideShutter()
        pred = net(torch.randn(2, 1, 64, 64))
        truth = torch.randn(2, 4, 64, 64)
        value = loss(pred, truth)
        torch.testing.assert_close(value, loss(pred, truth.flip(1)))
        value.backward()
        for p in net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(p.grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            loss(pred[:, :3], truth)
