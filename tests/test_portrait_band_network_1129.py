import unittest

import torch
from torch.nn import functional as F

from portrait_band_network_1129 import BandNetwork, correction, objective


class BandNetworkTests(unittest.TestCase):
    def test_projection(self):
        low = torch.rand(2, 1, 16, 6)*255.
        out = BandNetwork()(low)
        self.assertEqual(out.shape, (2, 1, 64, 96))
        torch.testing.assert_close(F.avg_pool2d(out, (4, 16)), low, atol=.0002, rtol=1.e-6)

    def test_continuous(self):
        low = torch.linspace(0., 1., 8)[None, None, None, :].expand(1, 1, 16, 8)
        result = correction(torch.zeros(1, 1, 64, 128), low)
        self.assertLess(float(result.diff(dim=-1).abs().max()), .05)

    def test_learning(self):
        y = BandNetwork()(torch.rand(1, 1, 8, 4)*180.)
        self.assertEqual(objective(y, y).item(), 0.)
        y.retain_grad()
        objective(y, torch.rand_like(y)*180.).backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertGreater(float(y.grad.norm()), 0.)

    def test_reject_color(self):
        with self.assertRaises(ValueError):
            BandNetwork()(torch.zeros(1, 3, 4, 4))