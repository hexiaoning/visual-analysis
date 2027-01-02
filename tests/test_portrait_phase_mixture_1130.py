import unittest
import torch
from torch.nn import functional as F

from portrait_phase_mixture_1130 import MomentDecoder, constrain, moment, ContrastDistribution, draws, likelihood


class MomentTests(unittest.TestCase):
    def test_exact_float_constraints(self):
        low = 100.*torch.rand(3, 1, 8, 4)
        slope = torch.randn_like(low)*12.
        model = MomentDecoder()
        z = model(low, slope)
        torch.testing.assert_close(moment(z), slope, atol=.0001, rtol=.0001)
        torch.testing.assert_close(F.avg_pool2d(z, (4, 16)), low, atol=.0001, rtol=.0001)
        z.abs().mean().backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_mirror(self):
        z = torch.randn(2, 1, 32, 64)
        torch.testing.assert_close(moment(z.flip(-1)), -moment(z).flip(-1))
        torch.testing.assert_close(constrain(z, F.avg_pool2d(z, (4, 16)), moment(z)), z)

    def test_partial_cells(self):
        with self.assertRaises(ValueError):
            moment(torch.rand(2, 1, 16, 17))

    def test_distribution(self):
        obs = torch.rand(1, 1, 128, 32)*255.
        model = ContrastDistribution()
        mu, scale = model(obs)
        self.assertTrue((scale > 0).all())
        likelihood(mu, scale, torch.zeros_like(mu)).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        with torch.no_grad():
            bank = draws(MomentDecoder(), obs, mu, scale)
            torch.testing.assert_close(F.avg_pool2d(bank, (4, 16)), obs.expand_as(mu).expand(7, -1, -1, -1),
                                       atol=.0002, rtol=.0001)
            slopes = moment(bank)
            torch.testing.assert_close((slopes[1::2]+slopes[2::2])*.5,
                                       mu.expand(3, -1, -1, -1), atol=.0001, rtol=.0001)
            with self.assertRaises(ValueError):
                draws(MomentDecoder(), obs, mu, -scale)