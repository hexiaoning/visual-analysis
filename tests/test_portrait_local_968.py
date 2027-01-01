import unittest

import numpy as np

from portrait_local_968 import blend, coefficients, gram, render


class LocalTests(unittest.TestCase):
    def test_blend(self):
        masks = blend()
        self.assertEqual(masks.shape, (4, 512, 512))
        self.assertLessEqual(masks.sum(0).max(), 1.000001)
        self.assertEqual([int(masks[:, y, x].argmax()) for x, y in
                          [(192, 236), (320, 236), (256, 312), (256, 374)]], list(range(4)))

    def test_opposite_fields(self):
        c = np.full((512, 512, 3), 100, np.uint8)
        stack = np.zeros((12, 512, 512), 'f')
        stack[4] = 8.
        w = np.zeros((4, 2, 8), 'f')
        w[0, 0, 0] = 1.
        a, b, d, e = render(c, stack, w)
        np.testing.assert_array_equal(a+b, 2*c)
        np.testing.assert_array_equal(d, e)
        self.assertGreater(int(b[236, 192, 0]), 100)
        self.assertEqual(int(b[374, 256, 0]), 100)
        w[2] = np.nan
        with self.assertRaises(ValueError):
            render(c, stack, w)

    def test_band_signals(self):
        rng = np.random.default_rng(968)
        q = rng.standard_normal((12, 512, 512), dtype='f')
        g = gram(q, q[4:8])
        self.assertEqual(g.shape, (4, 4, 16, 16))
        np.testing.assert_allclose(g[..., 4:8, :], g[..., 12:, :], atol=.0001)

    def test_locality(self):
        p = dict(mean=np.zeros(20), scale=np.ones(20), limits=np.ones(8),
                 bias=np.zeros((2, 8)), weight=np.ones((20, 2, 8)))
        x = np.zeros((4, 20))
        x[1] = 1.
        y = coefficients(x, p)
        self.assertEqual(y.shape, (4, 2, 8))
        self.assertEqual(np.count_nonzero(y), 16)