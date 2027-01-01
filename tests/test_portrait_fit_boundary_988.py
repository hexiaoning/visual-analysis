import unittest

import numpy as np
import torch

from portrait_fit_boundary_988 import batch, boundary_score, objective


class TestTraining(unittest.TestCase):
    def test_polarity_and_gradient(self):
        x = torch.randn(4, 1, 64, 64)
        y = torch.cat([x, -x, x, x, x], 1).requires_grad_()
        refs = x.expand(-1, 4, -1, -1)
        score = boundary_score(torch.cat([y, refs], 1))
        self.assertTrue((score[:, 0] > 0).all())
        self.assertTrue((score[:, 1] < 0).all())
        objective(y, refs).backward()
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_scale(self):
        data = np.zeros((2, 5, 512, 512), np.uint8)
        for scale in (1, 2):
            self.assertEqual(batch(data, np.random.default_rng(1), scale).shape, (8, 5, 64, 64))
        with self.assertRaises(ValueError):
            batch(data, np.random.default_rng(2), 3)