import unittest

import numpy as np
import torch

from portrait_exposure_curve import evaluate_path
from portrait_shutter_integral import render_biased_shutter
from portrait_split_exposure import SplitExposure, loss, merge_bands


class SplitExposureTests(unittest.TestCase):
    def test_separation(self):
        a = torch.arange(8.).reshape(1, 8, 1, 1).expand(1, 8, 32, 32)
        c = merge_bands(a)
        torch.testing.assert_close(c[:, :4], a[:, :4])
        torch.testing.assert_close(c[:, 4], torch.zeros_like(c[:, 4]))
        impulse = torch.zeros_like(a)
        impulse[:, 7, 12, 12] = 49.
        c = merge_bands(impulse)
        self.assertEqual(float(c[:, :4].abs().max()), 0.)
        self.assertEqual(float(c[:, 4].sum()), 0.)
        self.assertEqual(float(c[0, 4, 12, 12]), 48.)
        with self.assertRaises(ValueError):
            merge_bands(a[:, :7])

    def test_replay_and_basis(self):
        x = torch.full((1, 1, 32, 32), 128.)
        c = torch.randn(1, 5, 32, 32)*4.
        spans = [(j/7., (j+2)/7.) for j in range(-7, 7, 2)]
        expected = evaluate_path(x+c[:, :1], c[:, 1:], spans)
        image = np.full((32, 32, 3), 128, np.uint8)
        clips, _, bias = render_biased_shutter(image, c[0].numpy())
        np.testing.assert_allclose(clips[..., 0], expected[0].numpy(), atol=1.51)
        np.testing.assert_array_equal(clips.astype(int).sum(0), 7*(image+bias[..., None]))
        with self.assertRaises(ValueError):
            render_biased_shutter(image, np.zeros((6, 32, 32)))

    def test_all_heads_learn(self):
        torch.manual_seed(16)
        net = SplitExposure()
        x = torch.rand(2, 1, 48, 48)*255.
        target = torch.rand(2, 4, 48, 48)*255.
        c = net(x)
        z = loss(x, c, target)
        torch.testing.assert_close(z, loss(x, c, target.flip(1)))
        z.backward()
        grad = net.decode[-1].weight.grad
        self.assertTrue((grad.abs().flatten(1).sum(1) > 0).all())
        with self.assertRaises(ValueError):
            loss(x, c[:, :4], target)
