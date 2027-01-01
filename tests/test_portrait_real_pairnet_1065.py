import unittest
import torch
from portrait_real_pairnet_1065 import PairNet, loss_pair, energy_loss


class PairNetTest(unittest.TestCase):
    def test_time_symmetry(self):
        torch.manual_seed(9)
        p = torch.randn(2,2,48,48)
        y = torch.randn(2,4,48,48)
        for f in (loss_pair,energy_loss):
            torch.testing.assert_close(f(p,y),f(p.flip(1),y))
            torch.testing.assert_close(f(p,y),f(p,y.flip(1)))

    def test_gradients(self):
        x = torch.randn(2,1,48,48)
        p = PairNet()(x)
        self.assertEqual(tuple(p.shape),(2,2,48,48))
        y = torch.randn(2,4,48,48)
        cost = loss_pair(p,y)+energy_loss(p,y)
        grad = torch.autograd.grad(cost,p)[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()),0.)

    def test_equal(self):
        p = torch.zeros(1,2,48,48)
        y = torch.zeros(1,4,48,48)
        self.assertEqual(float(energy_loss(p,y)+loss_pair(p,y)),0.)
        with self.assertRaises(ValueError):
            loss_pair(y,p)