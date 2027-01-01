import unittest
import torch
from portrait_fit_joint_shutter_1021 import network, objective, predict


class ExposureObjective(unittest.TestCase):
    def test_reversal_and_gradient(self):
        x = torch.randn(4, 2, 64, 64)
        net = network()
        y = predict(net, x)
        targets = torch.randn(4, 4, 64, 64)
        valid = torch.ones_like(targets[:, :1])
        score = objective(y, targets, valid)
        torch.testing.assert_close(score, objective(y, targets.flip(1), valid))
        score.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_mask(self):
        y = torch.randn(4, 3, 64, 64)
        t = torch.randn(4, 4, 64, 64)
        valid = torch.ones_like(t[:, :1])
        valid[:, :, :24] = 0.
        before = objective(y, t, valid)
        t[:, :, :24] += 500
        torch.testing.assert_close(objective(y, t, valid), before)
        with self.assertRaises(ValueError):
            objective(y[:3], t[:3], valid[:3])