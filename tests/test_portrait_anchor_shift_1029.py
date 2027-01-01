import unittest

import numpy as np

from portrait_anchor_shift_1029 import endpoints, relative, render


class TestAnchors(unittest.TestCase):
    def test_static(self):
        a = np.random.default_rng(5).normal(size=(128, 128)).astype('f')
        np.testing.assert_array_equal(endpoints(a, a), 0)

    def test_rigid(self):
        a = np.random.default_rng(6).normal(size=(128, 128)).astype('f')
        b = .5*(np.roll(a, -2, 0)+np.roll(a, 3, 1))
        p = endpoints(b, a)
        for pair in p:
            self.assertEqual(set(map(tuple, pair)), {(0, 8), (-12, 0)})
        np.testing.assert_array_equal(np.stack(relative(p)), 0)

    def test_order_and_translation(self):
        p = np.array([[[0, 0], [8, 4]], [[0, 4], [12, 4]],
                      [[4, 0], [12, 8]], [[0, 0], [4, 4]]], 'f')
        a, b = relative(p)
        p[2] = p[2, ::-1].copy()
        c, d = relative(p+7)
        np.testing.assert_allclose(a, c)
        np.testing.assert_allclose(b, d)
        np.testing.assert_allclose(d.sum(0), 0)
        self.assertGreater(np.linalg.norm(b), 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            relative(np.full((4, 2, 2), np.inf))
        with self.assertRaises(ValueError):
            endpoints(np.ones(128), np.ones(128))

    def test_render(self):
        x = np.random.default_rng(7).integers(0, 256, (512, 512, 3), 'uint8')
        np.testing.assert_array_equal(render(x, np.zeros((4, 2))), x)
        y = render(x, np.array([[4, 2], [0, 0], [0, 0], [0, 0]]))
        np.testing.assert_array_equal(y[:16], x[:16])
        self.assertFalse(np.array_equal(y, x))