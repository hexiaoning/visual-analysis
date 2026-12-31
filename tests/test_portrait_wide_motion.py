import unittest

import torch

from portrait_wide_motion import WideMotion


class WideMotionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(903)
        self.model = WideMotion()

    def test_batched_non_square(self):
        x = torch.rand(2, 1, 48, 64)*255
        with torch.no_grad():
            y = self.model(x)
            self.assertEqual(y.shape, (2, 5, 48, 64))
            torch.testing.assert_close(y[:1], self.model(x[:1]), rtol=1e-5, atol=1e-4)

    def test_residual_identity(self):
        with torch.no_grad():
            for p in self.model.detail[-1].parameters():
                p.zero_()
            x = torch.rand(1, 1, 64, 64)*255
            torch.testing.assert_close(self.model(x), x.expand(-1, 5, -1, -1))

    def test_long_range_support(self):
        x = (torch.rand(1, 1, 112, 112)*255).requires_grad_()
        self.model(x)[0, 2, 56, 56].backward()
        self.assertGreater(x.grad[..., :16].abs().sum().item(), 0.)
        for stage in (self.model.start, self.model.reduce, self.model.expand,
                      self.model.detail[-1]):
            self.assertGreater(stage.weight.grad.abs().sum().item(), 0.)
