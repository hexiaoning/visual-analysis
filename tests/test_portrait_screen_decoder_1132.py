import unittest

import torch
from portrait_screen_decoder_1132 import ScreenDecoder, degrade, loss, prepare


class DecoderTests(unittest.TestCase):
    def test_training(self):
        torch.manual_seed(1132)
        net = ScreenDecoder()
        x = torch.rand(2, 3, 32, 32)
        for k in range(3):
            a = degrade(x, 14, k)
            self.assertEqual(a.shape, x.shape)
            self.assertTrue(((a >= 0.) & (a <= 1.)).all())
            v = loss(net(a), x)
            v.backward()
            self.assertTrue(torch.isfinite(v))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            ScreenDecoder()(torch.rand(1, 1, 32, 32))
        with self.assertRaises(ValueError):
            degrade(torch.rand(1, 3, 32, 64), 15, 1)
        with self.assertRaises(ValueError):
            degrade(torch.rand(1, 3, 32, 32), 15, 3)

    def test_flip_ensemble(self):
        with self.assertRaises(ValueError):
            prepare(torch.nn.Identity(), torch.zeros(3, 128, 128))
        img = torch.full((128, 128, 3), 42, dtype=torch.uint8)
        result = prepare(torch.nn.Identity(), img)
        self.assertEqual(result.shape, (512, 512, 3))
        self.assertTrue((result == 42).all())