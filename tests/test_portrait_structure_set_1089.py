import unittest
import torch
from portrait_structure_set_1089 import structure_loss, relations


class StructureTests(unittest.TestCase):
    def test_one_assignment(self):
        torch.manual_seed(89)
        x = torch.randn(2, 4, 40, 48)
        reordered = x[:, [3, 0, 2, 1]]
        self.assertAlmostEqual(float(structure_loss(x, reordered)), 0., places=5)
        reordered[:, :, :, :24] = x[:, :, :, :24]
        self.assertGreater(float(structure_loss(x, reordered)), .1)

    def test_static_penalty_and_gradient(self):
        a = torch.zeros(1, 4, 32, 32)
        b = a.clone()
        b[0, 0, :, 16:] = 1
        b.requires_grad_()
        loss = structure_loss(b, a)
        self.assertGreater(loss.item(), structure_loss(a, a).item())
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, b)[0]).all())
        with self.assertRaises(ValueError):
            structure_loss(a[:, :2], b)

    def test_constant_intensity_shift(self):
        x = torch.rand(1, 4, 32, 32)
        y = x+torch.arange(4).view(1, 4, 1, 1)
        self.assertTrue(torch.allclose(relations(x)[0], relations(y)[0], atol=1e-5))