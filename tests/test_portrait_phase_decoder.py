import unittest

import torch
from portrait_phase_decoder import PhaseDecoder
from portrait_wide_shutter import loss


class PhaseDecoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        self.model = PhaseDecoder()
        self.x = 255*torch.rand(2, 1, 48, 64)

    def test_constant(self):
        x = torch.full_like(self.x, 115.)
        torch.testing.assert_close(self.model(x), x.expand(-1, 5, -1, -1))

    def test_offsets(self):
        y = self.model(self.x)
        self.assertEqual(y.shape, (2, 5, 48, 64))
        self.assertLessEqual((y-self.x).abs().max(), 64.)
        torch.testing.assert_close(self.model(self.x+10), y+10, rtol=1.e-5, atol=1.e-4)

    def test_invalid(self):
        for x in (self.x[0], self.x[..., :-1], self.x[:, :, :8], self.x.expand(-1, 2, -1, -1)):
            with self.assertRaises(ValueError):
                self.model(x)

    def test_gradients(self):
        loss(self.model(self.x), self.x.expand(-1, 4, -1, -1)).backward()
        for p in self.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum(), 0.)
