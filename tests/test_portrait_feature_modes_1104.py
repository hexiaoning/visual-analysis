import unittest
import torch

from portrait_feature_modes_1104 import LocalSpectrum, ridge_loss, ridge_targets


class FeatureModes(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(104)
        torch.set_num_threads(2)

    def test_appearance_order(self):
        base = torch.zeros(1, 4, 40, 40)
        base[:, :, 16:22] = torch.tensor([-.4, -1., -.1, -.7])[None, :, None, None]
        out = ridge_targets(base)
        self.assertTrue(torch.all(out[0, :, 19, 20].diff() < 0))

    def test_ties(self):
        frames = torch.tensor([0., .25, 1., .75]).view(1, 4, 1, 1).expand(1, 4, 36, 36)
        torch.testing.assert_close(ridge_targets(frames), torch.full_like(frames, .5))

    def test_permutation(self):
        frames = torch.randn(2, 4, 36, 32)
        a = ridge_targets(frames)
        b = ridge_targets(frames[:, [3, 1, 0, 2]])
        torch.testing.assert_close(a, b)
        self.assertTrue((a >= frames.min(1, keepdim=True).values-1.e-5).all())
        self.assertTrue((a <= frames.max(1, keepdim=True).values+1.e-5).all())

    def test_gradients(self):
        net = LocalSpectrum()
        pred = net(torch.randn(2, 1, 36, 36))
        ridge_loss(pred, torch.randn_like(pred)).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_shape(self):
        with self.assertRaises(ValueError):
            ridge_targets(torch.zeros(2, 3, 32, 32))
        with self.assertRaises(ValueError):
            ridge_targets(torch.zeros(2, 4, 31, 40))