import unittest

import torch

from portrait_appearance_modes import AppearanceModes, loss, variation_error


class VariationTests(unittest.TestCase):
    def test_relabel_and_common_offset(self):
        a = torch.rand(2, 4, 32, 40)*30
        b = a[:, [2, 1, 3, 0]]+torch.rand(2, 1, 32, 40)*10
        self.assertLess(float(variation_error(a, b)), 1.e-5)
        self.assertGreater(float(variation_error(a, a*0)), .5)
        with self.assertRaises(ValueError):
            variation_error(a[:, :3], a)

    def test_average_and_backward(self):
        net = AppearanceModes()
        output = net(torch.rand(2, 1, 48, 48)*255)
        torch.testing.assert_close(output[:, 0], output[:, 1:].mean(1),
                                   atol=.0001, rtol=0.)
        loss(output, torch.rand_like(output[:, 1:])*255).backward()
        self.assertTrue(torch.isfinite(net.decode[-1].weight.grad).all())
