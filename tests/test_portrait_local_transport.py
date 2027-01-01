import unittest

import torch

from portrait_local_transport import LocalTransport, sample_path, velocity_loss


class LocalMotionTests(unittest.TestCase):
    def test_mixed_motion(self):
        x = torch.arange(32.).repeat(1, 1, 32, 1)
        velocity = torch.zeros(1, 2, 32, 32)
        velocity[:, 0, 16:] = 3.
        y = sample_path(x, velocity)
        torch.testing.assert_close(y[:, :, :16], x[:, :, :16].expand(-1, 5, -1, -1))
        torch.testing.assert_close(y[0, :, 20, 16], torch.tensor([16., 13., 15., 17., 19.]))
        rev = sample_path(x, -velocity)
        torch.testing.assert_close(y[:, 1:], rev[:, 1:].flip(1))

    def test_global_sign_only(self):
        v = torch.ones(2, 2, 4, 4)
        t = v.clone()
        t[0] *= -1
        self.assertAlmostEqual(float(velocity_loss(t, v)), 0.)
        t[:, :, :2] *= -1
        self.assertGreater(float(velocity_loss(t, v)), .1)
        with self.assertRaises(ValueError):
            velocity_loss(t, v[:, :1])

    def test_learned_motion(self):
        net = LocalTransport()
        y, v = net(torch.rand(2, 1, 32, 48)*255, with_motion=True)
        self.assertEqual(y.shape, (2, 5, 32, 48))
        self.assertEqual(v.shape, (2, 2, 4, 6))
        y[:, 1].square().mean().backward()
        for m in [net.motion, net.decode]:
            self.assertGreater(float(m[-1].weight.grad.norm()), 0.)
        with self.assertRaises(ValueError):
            net(torch.zeros(1, 1, 42, 48))
