import unittest

import torch

from portrait_two_trajectories import TwoTrajectories, loss


class TestTrajectories(unittest.TestCase):
    def test_mean_and_gradients(self):
        net = TwoTrajectories()
        x = torch.rand(2, 1, 64, 64)*255
        y = net(x)
        clips = y.reshape(2, 2, 4, 64, 64)
        replay = (clips*net.weights).sum(2)
        torch.testing.assert_close(replay, x.expand_as(replay), atol=.0001, rtol=0.)
        truth = torch.rand_like(y[:, :4])*255
        val = loss(y, truth)
        torch.testing.assert_close(val, loss(y.roll(4, 1), truth.flip(1)))
        val.backward()
        self.assertTrue(torch.isfinite(net.decode[-1].weight.grad).all())
        with self.assertRaises(ValueError):
            loss(y[:, :7], truth)
