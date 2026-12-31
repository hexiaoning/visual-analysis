import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from portrait_band_loss import assignment_loss


@unittest.skipUnless(torch is not None, "optional training dependency")
class BandTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(897)
        self.t = torch.rand(2, 4, 32, 36)*255
        self.y = torch.cat((self.t.mean(1, keepdim=True), self.t), 1)

    def test_permutation(self):
        perm = self.t.clone()
        perm[0] = perm[0, [3, 2, 0, 1]]
        torch.testing.assert_close(assignment_loss(self.y, self.t), assignment_loss(self.y, perm))

    def test_duplicates(self):
        base = assignment_loss(self.y, self.t)
        collapse = self.y[:, :1].expand_as(self.y)
        self.assertLess(base, assignment_loss(collapse, self.t))
        self.assertLess(base, assignment_loss(self.y[:, [0, 1, 1, 3, 4]], self.t))

    def test_finite(self):
        for p, t in ((self.y.flip(-1), self.t), (self.y*0, self.t*0)):
            p.requires_grad_()
            loss = assignment_loss(p, t)
            loss.backward()
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_shape(self):
        with self.assertRaises(ValueError):
            assignment_loss(self.y[:, :4], self.t)
