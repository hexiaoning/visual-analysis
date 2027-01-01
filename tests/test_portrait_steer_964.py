import unittest

import numpy as np

from portrait_steer_964 import design, fit, pair, target


class SteerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(964)
        self.x = rng.normal(size=(64, 64, 4)).astype('f')
        self.y = rng.normal(size=(64, 64)).astype('f')

    def test_time_reversal(self):
        a, s = design(self.y, self.x, self.x.sum(2))
        b, t = design(self.y, -self.x, -self.x.sum(2))
        np.testing.assert_allclose(a, -b, atol=1.e-6)
        np.testing.assert_array_equal(s, t)

    def test_label_order(self):
        frames = self.x.transpose(2, 0, 1)
        np.testing.assert_allclose(target(frames, self.y), target(frames[::-1], self.y))

    def test_limited_step(self):
        base = np.full((64, 64, 3), [2, 10, 250], 'uint8')
        a, b = pair(base, self.y*100, 2.)
        np.testing.assert_array_equal(a.astype(int)+b, base.astype(int)*2)
        self.assertLessEqual(np.abs(a.astype(int)-base).max(), 2)

    def test_fit(self):
        data = np.random.default_rng(1).normal(size=(200, 32))
        beta = fit(data, data[:, 1])['beta']
        self.assertGreater(beta[1], .99)
        with self.assertRaises(ValueError):
            fit(data, data[:, :1])