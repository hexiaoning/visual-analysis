import unittest
import torch
from portrait_fit_joint_structure_1001 import joint, loss, network


class JointTests(unittest.TestCase):
    def test_structure(self):
        torch.manual_seed(4)
        x = torch.randn(2, 4, 48, 48)*10
        self.assertGreater(loss(x[:, :1].expand_as(x), x).item(), loss(x, x).item())
        self.assertGreater(loss(2*x, x).item(), loss(x, x).item())
        self.assertTrue(torch.allclose(loss(x.flip(1), x), loss(x, x)))

    def test_gradient(self):
        net = network()
        a = torch.randn(2, 1, 48, 48)
        v = loss(net(a), torch.randn(2, 4, 48, 48))
        v.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_validate(self):
        z = torch.ones(2, 3, 48, 48)
        with self.assertRaises(ValueError):
            joint(z, z)