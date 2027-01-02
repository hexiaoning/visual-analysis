import unittest

import torch
from portrait_temporal_residual_1094 import TemporalResidual, trajectory_loss


class TemporalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(94)
        torch.set_num_threads(2)
        self.x = torch.randn(2, 4, 32, 32)

    def test_reverse_independently(self):
        y = torch.randn_like(self.x)
        z = y.clone()
        z[0] = z[0].flip(0)
        torch.testing.assert_close(trajectory_loss(self.x, y), trajectory_loss(self.x, z))

    def test_swap_middle_rejected(self):
        ref = self.x
        self.assertLess(trajectory_loss(ref, ref).abs(), 1e-5)
        self.assertGreater(trajectory_loss(ref, ref[:, [0, 2, 1, 3]]), .1)

    def test_no_local_time_flip(self):
        y = self.x.clone()
        y[..., :16] = y.flip(1)[..., :16]
        self.assertGreater(trajectory_loss(self.x, y), .1)

    def test_static(self):
        truth = self.x[:, :1].expand_as(self.x)
        self.assertLess(trajectory_loss(truth, truth).abs(), 1e-5)

    def test_network(self):
        model = TemporalResidual()
        raw = self.x[:, :1]
        pred = model(raw)
        self.assertEqual(pred.shape, self.x.shape)
        self.assertLessEqual((pred-raw).abs().max(), 1.50001)
        trajectory_loss(pred, self.x).backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue((model.head.weight.grad.flatten(1).norm(dim=1)>0).all())

    def test_shared_drift(self):
        model = TemporalResidual()
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(torch.tensor([0., .3, 0., 0.]))
        z = model(self.x[:, :1])
        self.assertTrue((z.diff(dim=1)>0).all())
        torch.testing.assert_close(z.mean(1), self.x[:, 0])

    def test_wrong_shapes(self):
        with self.assertRaises(ValueError):
            TemporalResidual()(self.x)
        with self.assertRaises(ValueError):
            trajectory_loss(self.x[:, :3], self.x[:, :3])