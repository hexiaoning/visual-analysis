import unittest
import torch
from portrait_flow_texture import FlowTexture, loss, spread_error


class FlowTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.rand(2, 1, 48, 64)*128+32
        self.net = FlowTexture()

    def test_zero_mean_displacement(self):
        d = self.net.displacement(self.x)
        self.assertEqual(d.shape, (2, 4, 2, 48, 64))
        self.assertLess(d.mean(1).abs().max().item(), 1.e-6)

    def test_zero_motion(self):
        with torch.no_grad():
            for p in self.net.motion.parameters():
                p.zero_()
            torch.testing.assert_close(self.net(self.x), self.net.texture(self.x),
                                       atol=.002, rtol=0)

    def test_fixed_anchor(self):
        torch.testing.assert_close(self.net(self.x)[:, :1], self.net.texture(self.x)[:, :1])

    def test_spread(self):
        t = torch.randn(2, 4, 48, 64)
        self.assertLess(spread_error(t.flip(1), t), 1.e-5)
        self.assertGreater(spread_error(t[:, :1].expand_as(t), t), .1)

    def test_both_branches(self):
        loss(self.net(self.x), self.x.expand(-1, 4, -1, -1)).backward()
        for module in (self.net.texture, self.net.motion):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum() for g in grads), 0.)
