import unittest
import torch
from portrait_robust_exposure import robust_set_loss


class RobustExposureTest(unittest.TestCase):
    def setUp(self):
        self.t = torch.randn(2, 4, 48, 48, generator=torch.Generator().manual_seed(7))*18+128
        self.p = torch.cat((self.t.mean(1, keepdim=True), self.t), 1)

    def test_permutation(self):
        expected = robust_set_loss(self.p, self.t)
        for p, t in [(self.p[:, [0, 4, 1, 2, 3]], self.t), (self.p, self.t.flip(1))]:
            torch.testing.assert_close(robust_set_loss(p, t), expected)

    def test_duplicate_hurts(self):
        bad = self.p.clone()
        bad[:, 2:] = self.p[:, 1:2]
        self.assertGreater(robust_set_loss(bad, self.t), robust_set_loss(self.p, self.t))

    def test_gradient(self):
        p = self.p.clone().requires_grad_()
        robust_set_loss(p, self.t).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue((p.grad.abs().sum((2, 3)) > 0).all())

    def test_shape(self):
        with self.assertRaises(ValueError):
            robust_set_loss(self.p[:, 1:], self.t)
