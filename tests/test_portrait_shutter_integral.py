import unittest

import numpy as np

from portrait_shutter_integral import average_coefficients, render_shutter


class ShutterIntegralTests(unittest.TestCase):
    def test_additive_and_continuous(self):
        np.testing.assert_allclose(average_coefficients(-1., 1.), 0., atol=1.e-14)
        for a, c, b in [(-1., -.2, .9), (-.7, .4, 1.)]:
            avg = lambda s, t: np.array(average_coefficients(s, t))
            np.testing.assert_allclose((b-a)*avg(a, b),
                                       (c-a)*avg(a, c)+(b-c)*avg(c, b), atol=1.e-12)
            np.testing.assert_allclose(avg(c, c), avg(c-1.e-6, c+1.e-6), atol=1.e-9)
        with self.assertRaises(ValueError):
            average_coefficients(.9, -.2)

    def test_bytes_and_saturated_colors(self):
        rng = np.random.default_rng(1)
        x = rng.integers(0, 256, (62, 37, 3), dtype=np.uint8)
        x[:, 0, :] = [0, 255, 32]
        motion = rng.normal(size=(4, *x.shape[:2]))*200
        for n in (2, 3, 7, 12, 32):
            frames, instantaneous = render_shutter(x, motion, n)
            np.testing.assert_array_equal(frames.sum(0), n*x.astype(int))
            self.assertEqual(instantaneous.dtype, np.uint8)
            self.assertTrue(np.all(instantaneous[:, :, 0, :] == x[:, 0, :]))

    def test_linear_change(self):
        x = np.full((1, 1, 3), 128, dtype=np.uint8)
        a = np.zeros((4, 1, 1))
        a[0] = 21
        clip, sharp = render_shutter(x, a)
        np.testing.assert_array_equal(clip[:, 0, 0, 0], np.arange(110, 147, 6))
        np.testing.assert_array_equal(sharp[:, 0, 0, 0], np.arange(107, 150, 7))
        with self.assertRaises(ValueError):
            render_shutter(x, a[:3])
