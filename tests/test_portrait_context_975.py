import unittest

import numpy as np

from portrait_context_975 import context


class ContextTests(unittest.TestCase):
    def test_flat(self):
        z = context(np.full((512, 512), 42, np.uint8))
        self.assertEqual(z.shape, (176,))
        self.assertEqual(z.dtype, np.float32)
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_array_equal(z[:16], 0.)

    def test_distant_content(self):
        x = np.zeros((512, 512), 'f')
        baseline = context(x)
        x[:64] = 255.
        np.testing.assert_array_equal(context(x), baseline)
        x[380:400, 360:380] = 200.
        self.assertFalse(np.array_equal(context(x), baseline))

    def test_orientation(self):
        x = np.tile(np.arange(512, dtype='f'), (512, 1))
        a, b = [context(q).reshape(11, 4, 4) for q in (x, x.T)]
        for j in (3, 6, 9):
            np.testing.assert_allclose(a[j], -b[j].T, atol=.0001)

    def test_invalid(self):
        for q in (np.ones(6), np.full((512, 512), np.nan)):
            with self.assertRaises(ValueError):
                context(q)