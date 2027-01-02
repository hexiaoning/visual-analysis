import unittest
import torch
from portrait_local_spectrum_1088 import LocalSpectrum, local_loss


class LocalTests(unittest.TestCase):
    def test_shared_permutation(self):
        torch.manual_seed(8)
        x = torch.randn(2, 4, 32, 32)
        y = x[:, [1, 0, 3, 2]]
        self.assertAlmostEqual(float(local_loss(y, x)), 0., places=5)
        y[..., :16] = x[..., :16]
        self.assertGreater(float(local_loss(y, x)), .1)

    def test_pixel_grid(self):
        x = torch.randn(1, 1, 34, 39)
        p = LocalSpectrum()(x)
        self.assertEqual(p.shape, (1, 4, 34, 39))
        loss = local_loss(p, x.expand_as(p))
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss, p)[0]).all())
        with self.assertRaises(ValueError):
            local_loss(p, x)