import unittest

import torch
from portrait_band_feasibility import defect, loss


class TextureLossTest(unittest.TestCase):
    def test_direction_and_gain(self):
        t = torch.tensor([1., -1.]).reshape(1, 1, 1, 2)
        p = torch.cat([t, t*.1, -t, 2*t], 1)
        d = defect(p, t, .35).flatten()
        self.assertEqual(d[0], 0)
        self.assertTrue((d[1:] > 0).all())
        self.assertGreater(d[2], d[3])

    def test_permute(self):
        torch.manual_seed(918)
        a = torch.randn(2, 5, 48, 64)
        b = torch.randn(2, 4, 48, 64)
        torch.testing.assert_close(loss(a, b), loss(a[:, [0, 3, 4, 1, 2]], b.flip(1)))

    def test_flat(self):
        a = torch.full((1, 5, 48, 48), 40., requires_grad=True)
        loss(a, torch.full((1, 4, 48, 48), 40.)).backward()
        self.assertTrue(torch.isfinite(a.grad).all())
