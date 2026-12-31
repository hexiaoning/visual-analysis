import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from portrait_burst_luma import Burst, exposure_loss, texture_loss


@unittest.skipUnless(torch is not None, "optional training dependency")
class BurstTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.target = torch.rand(2, 4, 32, 48)*255
        self.net = Burst()

    def test_single_exposure(self):
        x = self.target.mean(1, keepdim=True)
        self.assertEqual(self.net(x).shape, (2, 5, 32, 48))
        with torch.no_grad():
            self.net.end.weight.zero_()
            self.net.end.bias.zero_()
            torch.testing.assert_close(self.net(x), x.expand(-1, 5, -1, -1))

    def test_reversal_per_crop(self):
        y = self.net(self.target[:, :1])
        reverse = self.target.clone()
        reverse[0] = reverse[0].flip(0)
        for loss in exposure_loss, texture_loss:
            torch.testing.assert_close(loss(y, self.target), loss(y, reverse))

    def test_order_matters(self):
        y = torch.cat((self.target.mean(1, keepdim=True), self.target), 1)
        for loss in exposure_loss, texture_loss:
            self.assertLess(loss(y, self.target), loss(y, self.target[:, [1, 0, 2, 3]]))

    def test_gradients(self):
        for loss in exposure_loss, texture_loss:
            self.net.zero_grad()
            loss(self.net(self.target[:, :1]), self.target).backward()
            for p in self.net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(self.net.end.weight.grad.abs().sum(), 0)

    def test_wrong_target_count(self):
        with self.assertRaises(ValueError):
            exposure_loss(self.net(self.target[:, :1]), self.target[:, :3])
