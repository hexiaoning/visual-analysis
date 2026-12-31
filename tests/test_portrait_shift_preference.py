import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from portrait_shift_preference import robust_loss


@unittest.skipUnless(torch is not None, "optional training dependency")
class RobustTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(897)
        self.t = torch.rand(2, 4, 32, 36)*255
        self.y = torch.cat((self.t.mean(1, keepdim=True), self.t), 1)

    def test_permutation(self):
        perm = self.t.clone()
        perm[0] = perm[0, [3, 2, 0, 1]]
        torch.testing.assert_close(robust_loss(self.y, self.t), robust_loss(self.y, perm))

    def test_duplicates(self):
        base = robust_loss(self.y, self.t)
        collapse = self.y[:, :1].expand_as(self.y)
        self.assertLess(base, robust_loss(collapse, self.t))
        self.assertLess(base, robust_loss(self.y[:, [0, 1, 1, 3, 4]], self.t))

    def test_finite(self):
        for p, t in ((self.y.flip(-1), self.t), (self.y*0, self.t*0)):
            p.requires_grad_()
            loss = robust_loss(p, t)
            loss.backward()
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_shape(self):
        with self.assertRaises(ValueError):
            robust_loss(self.y[:, :4], self.t)

    def test_shift_order(self):
        from portrait_shift_preference import _gradient_matches
        z = _gradient_matches(self.t, self.t.roll(1, dims=3))
        self.assertEqual(z.shape, (2, 5, 4, 4))
        self.assertTrue(torch.all(z.diagonal(dim1=2, dim2=3).argmax(1) == 1))
