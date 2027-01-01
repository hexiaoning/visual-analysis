import unittest

import numpy as np

from portrait_riesz_971 import pair, riesz, directions


class PhaseTests(unittest.TestCase):
    def test_dc(self):
        q = riesz(np.full((65, 54), 20., 'f'))
        self.assertEqual(q.shape, (65, 54, 2))
        np.testing.assert_allclose(q, 0., atol=1.e-4)

    def test_parity(self):
        q = np.random.default_rng(971).standard_normal((64, 92))
        a, b = riesz(q), riesz(q[:, ::-1])[:, ::-1]
        np.testing.assert_allclose(a, b*np.array([-1, 1]), atol=2.e-5)

    def test_gray_limits(self):
        rng = np.random.default_rng(971)
        q = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        a, b = pair(q, rng.standard_normal((64, 64))*50)
        np.testing.assert_array_equal(a.astype(int)+b, q.astype(int)*2)
        self.assertTrue(np.any(a != b))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            riesz(np.full((10, 4), np.nan))
        with self.assertRaises(ValueError):
            pair(np.zeros((10, 4, 3), np.uint8), np.zeros((4, 10)))

    def test_no_variation(self):
        x = np.full((512, 512, 3), 112, np.uint8)
        a, b = directions(x, x, [x, x])
        np.testing.assert_allclose(a, 0., atol=.001)
        np.testing.assert_allclose(b, 0., atol=.001)