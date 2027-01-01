import unittest

import torch

from portrait_exposure_curve import ExposureCurve, evaluate_path, loss


class CurveTests(unittest.TestCase):
    def test_replay_and_temporal_reversal(self):
        x = torch.rand(2, 1, 48, 48)*255.
        net = ExposureCurve()
        a = net(x)
        self.assertEqual(a.shape, (2, 4, 48, 48))
        y = evaluate_path(x, a, [(-1., 1.)])
        torch.testing.assert_close(y, x)
        target = torch.rand_like(a)*255.
        cost = loss(x, a, target)
        torch.testing.assert_close(cost, loss(x, a, target.flip(1)))
        cost.backward()
        self.assertGreater(float(net.decode[-1].weight.grad.norm()), 0.)
        with self.assertRaises(ValueError):
            loss(x, a, target[:, 1:])
