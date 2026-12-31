import unittest
import torch
from portrait_best_of import Alternatives, coverage_loss
from portrait_temporal_basis import TemporalBasis


class AlternativeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(904)
        self.x = torch.rand(2, 9, 32, 40)*255
        self.y = torch.rand(2, 4, 32, 40)*255

    def test_initialize(self):
        original = TemporalBasis()
        model = Alternatives()
        model.initialize(original.state_dict())
        z = self.x[:, :1]
        torch.testing.assert_close(model(z)[:, :5], original(z), atol=5e-5, rtol=1e-5)

    def test_order_independent(self):
        a = coverage_loss(self.x, self.y)
        b = coverage_loss(self.x[:, [0, 3, 1, 4, 6, 7, 8, 5, 2]], self.y.flip(1))
        torch.testing.assert_close(a, b)

    def test_missing_view_costs_more(self):
        good = self.y[:, [0, 0, 1, 2, 3, 0, 1, 2, 3]]
        missing = good.clone()
        missing[:, [4, 8]] = good[:, [0, 0]]
        self.assertLess(coverage_loss(good, self.y), coverage_loss(missing, self.y))

    def test_gradients(self):
        self.x.requires_grad_()
        coverage_loss(self.x, self.y).backward()
        self.assertTrue(torch.isfinite(self.x.grad).all())
        self.assertTrue((self.x.grad.abs().sum((0, 2, 3)) > 0).all())

    def test_shape(self):
        with self.assertRaises(ValueError):
            coverage_loss(self.x[:, :8], self.y)
