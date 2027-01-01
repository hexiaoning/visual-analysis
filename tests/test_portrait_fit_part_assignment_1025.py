import unittest
import torch

from portrait_fit_part_assignment_1025 import match, objective


class Assignment(unittest.TestCase):
    def test_uses_each_reference_once(self):
        z = torch.zeros(4, 4)
        z[:, 1] = 1.
        self.assertAlmostEqual(match(z).item(), .25)
        self.assertAlmostEqual(match(torch.eye(4)).item(), 1.)
        with self.assertRaises(ValueError):
            match(torch.zeros(4, 3))

    def test_invariant(self):
        z = torch.rand(4, 4, 64, 64, requires_grad=True)
        t = torch.rand_like(z)
        mask = torch.ones_like(z[:, :1])
        value = objective(z, t, mask)
        torch.testing.assert_close(value, objective(z[:, [3, 1, 0, 2]], t.flip(1), mask))
        value.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):
            objective(z[:2], t[:2], mask[:2])