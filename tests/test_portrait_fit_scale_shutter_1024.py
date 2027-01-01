import unittest
import torch

from portrait_fit_scale_shutter_1024 import inputs, objective, subset


class ScaleTraining(unittest.TestCase):
    def test_split(self):
        data = [dict(clip=i) for i in range(11)]
        for k in (0, 8, 9, 10):
            actual = {r['clip'] for r in subset(data, k)}
            self.assertEqual(actual, set(range(11))-{1, 7}-({k} if k else set()))
        with self.assertRaises(ValueError):
            subset(data, 1)

    def test_loss(self):
        a = torch.rand(3, 3, 64, 64, requires_grad=True)
        b = torch.rand(3, 4, 64, 64)
        v = objective(a, b)
        torch.testing.assert_close(v, objective(a.flip(1), b))
        torch.testing.assert_close(v, objective(a, b.flip(1)))
        v.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertEqual(inputs(a[:, :1]).shape, (3, 2, 64, 64))