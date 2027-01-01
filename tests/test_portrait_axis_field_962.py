import unittest

import numpy as np

from portrait_axis_field_962 import synchronize


class AxisFieldTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(962).normal(size=(4, 4, 192, 192)).astype('f')
        self.w = np.array([1., .7, .6, .3])

    def test_reverse_all(self):
        a = synchronize(self.x, self.w)
        b = synchronize(self.x[:, ::-1], self.w)
        np.testing.assert_allclose(a, b[::-1], atol=1.e-5)

    def test_reverse_non_anchor(self):
        a = synchronize(self.x, self.w)
        self.x[2] = self.x[2, ::-1].copy()
        np.testing.assert_allclose(a, synchronize(self.x, self.w), atol=1.e-5)

    def test_zero_trust(self):
        np.testing.assert_array_equal(synchronize(self.x, np.zeros(4)), 0.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            synchronize(self.x, np.full(4, np.inf))

    def test_opposite_predictions(self):
        p = np.broadcast_to(np.array([-15., -7., 7., 15.])[None, :, None, None],
                            self.x.shape).copy()
        p[1::2] *= -1
        a = synchronize(p, np.ones(4))
        self.assertGreater(float(a[-1].min()), 14.)
        self.assertLess(float(a[0].max()), -14.)