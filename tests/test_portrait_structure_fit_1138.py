import unittest

import torch
from torch.nn import functional as F

from portrait_structure_fit_1138 import StructureFit, fit_flows, objective, sample


class FitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(2)

    def test_direction_and_padding(self):
        x = torch.arange(64.).reshape(1, 1, 8, 8)
        flow = torch.zeros(1, 2, 8, 8)
        self.assertTrue(torch.equal(sample(x, flow), x))
        flow[:, 0] = 1.
        y = sample(x, flow)
        torch.testing.assert_close(y[..., :-1], x[..., 1:])
        torch.testing.assert_close(y[..., -1], x[..., -1])

    def test_training(self):
        model = StructureFit()
        for factor in (2, 4):
            loss = objective(model, torch.rand(2, 1, 32, 32), factor)
            loss.backward()
            for param in model.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_repeatable(self):
        model = StructureFit().eval()
        high = torch.rand(1, 1, 128, 128)
        low = F.avg_pool2d(high, 4)
        a, scale = fit_flows(model, low, high, iterations=2)
        b, _ = fit_flows(model, low, high, iterations=2)
        torch.testing.assert_close(a, b)
        self.assertEqual(a.shape, (6, 2, 128, 128))
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue((scale > 0).all())
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_invalid(self):
        model = StructureFit()
        with self.assertRaises(ValueError):
            fit_flows(model, torch.zeros(1, 1, 32, 32), torch.full((1, 1, 128, 128), torch.nan))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 32, 32), torch.zeros(1, 1, 64, 64), 4)