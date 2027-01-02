import unittest
import torch
from portrait_strip_modes_1119 import StripModes, objective, detail_loss


class ModesTests(unittest.TestCase):
    def test_mean_and_gradients(self):
        net = StripModes()
        x = torch.rand(2,1,8,6)*255
        y = net(x)
        self.assertEqual(y.shape,(2,5,32,96))
        torch.testing.assert_close(y.reshape(2,5,8,4,6,16).mean((3,5)),x.expand(-1,5,-1,-1),
                                   rtol=1.e-5,atol=1.e-4)
        truth = torch.rand_like(y[:,:1])*255
        for loss in [objective(y,truth,.85),detail_loss(y,truth)]:
            net.zero_grad()
            loss.backward(retain_graph=True)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))