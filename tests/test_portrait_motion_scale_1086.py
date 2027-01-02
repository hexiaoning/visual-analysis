import unittest
import torch
from portrait_motion_scale_1086 import expose, amplitude, paired_loss


class ScaleTest(unittest.TestCase):
    def test_no_motion_and_balanced_lighting(self):
        x = torch.arange(128.).reshape(1, 1, 1, 128).expand(1, 1, 128, 128)+30
        f = torch.zeros(1, 4, 3, 32, 32)
        f[:, :2, 2] = -1
        f[:, 2:, 2] = 1
        d = torch.zeros(1, 2)
        torch.testing.assert_close(expose(x, f, d), x)
        f[:, :, 0] = 1
        torch.testing.assert_close(expose(x, f, d)[..., :-2], x[..., 2:])
        with self.assertRaises(ValueError):
            expose(x, f, d[:, :1])

    def test_order_and_drift(self):
        x = torch.zeros(1, 1, 128, 128)
        x[..., 64:] = 255
        f = torch.zeros(1, 4, 3, 32, 32)
        f[:, :2, 0] = 1
        f[:, 2:, 0] = -1
        d = torch.tensor([[2., 0.]])
        y = expose(x, f, d)
        torch.testing.assert_close(expose(x, f.flip(1), -d), y)
        self.assertGreater(float((y-x).abs().sum()), 0.)

    def test_amplitude_loss(self):
        x = torch.rand(4, 4, 3, 32, 32)
        x[:2] *= .1
        self.assertEqual(paired_loss(x, x, 2).item(), 0.)
        self.assertGreater(paired_loss(x.roll(2, 0), x, 2).item(), .1)
        self.assertEqual(amplitude(x).shape, (4, 3))
        with self.assertRaises(ValueError):
            paired_loss(x, x, 3)