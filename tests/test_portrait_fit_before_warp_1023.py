import unittest
import torch
from portrait_fit_before_warp_1023 import loss


class ExposureOrder(unittest.TestCase):
    def test_permutation(self):
        x = torch.rand((3, 3, 64, 64), requires_grad=True)
        y = torch.rand((3, 4, 64, 64))
        result = loss(x, y)
        torch.testing.assert_close(result, loss(x.flip(1), y))
        torch.testing.assert_close(result, loss(x, y.flip(1)))
        result.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_shape(self):
        with self.assertRaises(ValueError):
            loss(torch.zeros(2, 2, 64, 64), torch.zeros(2, 4, 64, 64))