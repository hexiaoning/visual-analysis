import unittest

import numpy as np

from portrait_gradient_gain import gain, limit_detail


class GradientGainTest(unittest.TestCase):
    def test_random_vectors(self):
        rng = np.random.default_rng(844)
        a, b = rng.standard_normal((2, 300, 7))
        b *= 2.
        def dot(u, v):
            return (u*v).sum(axis=1)
        aa, ab, bb = dot(a, a), dot(a, b), dot(b, b)
        t = gain(aa, ab, bb, .84)
        self.assertTrue(((t >= 0) & (t <= 1)).all())
        z = a + b*t[:, None]
        actual = dot(a, z)/np.sqrt(aa*dot(z, z))
        self.assertGreaterEqual(actual.min(), .84-1e-10)
        np.testing.assert_allclose(actual[t < 1], .84, atol=1e-10)

    def test_flat_parallel_and_reversal(self):
        a = np.array([0., 1., 1., 1.])
        ab = np.array([0., 4., -2., 0.])
        b = np.array([1., 16., 4., 4.])
        np.testing.assert_allclose(gain(a, ab, b, .8), [1., 1., .5, .375])

    def test_invalid(self):
        a = np.zeros(2)
        for c in (0., 1., float("nan")):
            with self.assertRaises(ValueError):
                gain(a, a, a, c)
        with self.assertRaises(ValueError):
            gain(a, a, np.array([0., np.nan]), .8)

    def test_identical_and_flat(self):
        rng = np.random.default_rng(844)
        a = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        np.testing.assert_array_equal(limit_detail(a, a), a)
        np.testing.assert_array_equal(limit_detail(np.zeros_like(a), a), a)
        with self.assertRaises(ValueError):
            limit_detail(a[:5], a)