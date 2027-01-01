import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "training environment only")
class SpreadTests(unittest.TestCase):
    def test_dispersion(self):
        from portrait_fit_quadratic_966 import dispersion
        x = torch.arange(60, dtype=torch.float64).reshape(3, 4, 5)
        gram = x@x.transpose(-2, -1)
        torch.testing.assert_close(dispersion(gram), x.var(1, unbiased=False).sum(-1))

    def test_reordering_and_collapse(self):
        from portrait_fit_quadratic_966 import spread_loss
        x = torch.diag(torch.arange(4, dtype=torch.float64))
        shuffled = x.flip((0, 1))
        self.assertAlmostEqual(spread_loss(x, shuffled).item(), 0.)
        self.assertGreater(spread_loss(torch.ones_like(x), x).item(), 0.)
        self.assertTrue(torch.isfinite(spread_loss(x, torch.zeros_like(x))))

    def test_gradients(self):
        from portrait_fit_quadratic_966 import spread_loss
        x = torch.eye(4, requires_grad=True)
        spread_loss(x, 2.*torch.eye(4)).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(x.grad.trace().item(), 0.)
