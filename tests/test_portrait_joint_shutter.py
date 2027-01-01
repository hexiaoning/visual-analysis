import unittest

import numpy as np
import torch

from portrait_joint_shutter import expose, fit


class JointShutterTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(938)
        self.pair = torch.rand(2, 3, 32, 32, generator=rng)
        self.offset = torch.randn(2, 2, 5, 5, generator=rng)
        self.v = torch.randn(1, 2, 4, 4, generator=rng)
        self.b = torch.randn(1, 2, 4, 4, generator=rng)

    def test_reverse_exposure(self):
        a, b, c = expose(self.pair, self.offset, self.v, self.b)
        x, y, z = expose(self.pair.flip(0), self.offset.flip(0), -self.v, self.b)
        torch.testing.assert_close(a.flip(0), x)
        torch.testing.assert_close(b.flip(0), y)
        torch.testing.assert_close(c, z)

    def test_static(self):
        a, b, c = expose(self.pair, self.offset*0, self.v*0, self.b*0)
        torch.testing.assert_close(a, self.pair)
        torch.testing.assert_close(b, self.pair)
        torch.testing.assert_close(c, self.pair.mean(0, keepdim=True))

    def test_gradients(self):
        params = [p.requires_grad_() for p in (self.offset, self.v, self.b)]
        expose(self.pair, *params)[2].square().mean().backward()
        for p in params:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum(), 0)

    def test_flat_field(self):
        images = np.full((3, 512, 512, 3), 105, np.uint8)
        *views, losses = fit(images, (1, 1))
        for x in views:
            np.testing.assert_array_equal(x, images[:2])
        self.assertTrue(np.isfinite(losses).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            expose(self.pair, self.offset, self.v, self.b, 4)
        with self.assertRaises(ValueError):
            fit(np.zeros((2, 512, 512, 3), np.uint8))
