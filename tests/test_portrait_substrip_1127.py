import unittest

import torch

from portrait_substrip_1127 import Substrip, loss


class SubstripTests(unittest.TestCase):
    def test_average(self):
        low = torch.rand(2, 1, 12, 8)*255
        out = Substrip()(low)
        self.assertEqual(out.shape, (2, 1, 48, 128))
        measured = torch.nn.functional.avg_pool2d(out, (4, 16))
        torch.testing.assert_close(measured, low, atol=.0002, rtol=1.e-6)

    def test_training(self):
        model = Substrip()
        y = model(torch.ones(1, 1, 8, 4)*128)
        self.assertEqual(loss(y, y).item(), 0.)
        loss(y, y.detach()+3).backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_shape(self):
        with self.assertRaises(ValueError):
            Substrip()(torch.ones(1, 3, 12, 8))