import unittest

import torch

from portrait_fit_bottleneck_985 import coverage, objective


class TestBottleneck(unittest.TestCase):
    def test_permutation(self):
        x = torch.eye(4)[None]
        self.assertEqual(coverage(x[:, [3, 2, 0, 1]]).item(), 1.)
        self.assertEqual(coverage(x[:, :, [2, 1, 3, 0]]).item(), 1.)

    def test_reusing_a_candidate_is_penalized(self):
        x = torch.zeros(1, 4, 4)
        x[0, 0] = 1.
        self.assertAlmostEqual(coverage(x).item(), .55/4)

    def test_balanced_assignment(self):
        x = torch.eye(4)
        x[-1, -1] = 0.
        x[0, 3] = x[3, 0] = .45
        self.assertAlmostEqual(coverage(x[None]).item(), .55*.725+.45*.45, places=6)

    def test_shared_order_and_gradients(self):
        torch.manual_seed(42)
        a = torch.randn(8, 5, 48, 48, requires_grad=True)
        b = a[:, 1:].detach().clone()
        cost = objective(a, b)
        cost.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertGreater(a.grad.abs().sum(), 0)
        self.assertTrue(torch.allclose(cost, objective(a, b.flip(1))))
        b[::2] = b[::2].flip(1)
        self.assertGreater(objective(a, b), cost)

    def test_missing_regions(self):
        with self.assertRaises(ValueError):
            objective(torch.zeros(3, 5, 48, 48), torch.zeros(3, 4, 48, 48))
        with self.assertRaises(ValueError):
            coverage(torch.zeros(4, 4))