import unittest
from portrait_set_motion_1085 import MotionSet, set_loss
import torch


class SetMotion(unittest.TestCase):
    def test_permutation_and_mismatch(self):
        torch.manual_seed(5)
        a = torch.randn(2, 4, 3, 32, 32)
        w = torch.ones(2, 1, 32, 32)
        b = a[:, [1, 3, 2, 0]]
        self.assertAlmostEqual(set_loss(a, b, w).item(), set_loss(a, a, w).item(), places=6)
        b[..., :16] = a[..., :16]
        self.assertGreater(set_loss(a, b, w).item(), .1)

    def test_center_and_gradient(self):
        out = MotionSet()(torch.randn(2, 1, 128, 128))
        self.assertLess(out.mean(1).abs().max().item(), 1e-5)
        loss = set_loss(out, torch.zeros_like(out), torch.ones(2, 1, 32, 32))
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, out)[0]).all())