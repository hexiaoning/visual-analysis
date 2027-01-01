import unittest

import numpy as np

from portrait_local_spectrum_995 import spectra
from portrait_phase_clusters_996 import decode, extremes, group_motion, phase, shifts


class MotionGroups(unittest.TestCase):
    def test_translation_cancelled(self):
        x = np.random.default_rng(11).normal(size=(9, 49, 4, 2)).astype('f')
        shift = np.random.default_rng(22).normal(size=(9, 1, 4, 2)).astype('f')
        a, b = group_motion(x)
        c, d = group_motion(x+shift)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_allclose(b, d, atol=1.e-5)
        np.testing.assert_allclose(b.mean(1), 0., atol=1.e-6)

    def test_horizontal_and_vertical_phase(self):
        t = np.array([[[3., 4.], [-3., 0.], [0., 7.], [0., 0.]]])
        f = phase(t)
        np.testing.assert_allclose(shifts(f), t, atol=.01)
        np.testing.assert_allclose(f*phase(-t), 1., atol=1.e-6)
        y = np.random.default_rng(23).integers(0, 255, (512, 512), dtype='u1')
        x = spectra(y)
        z = spectra(np.roll(y, (4, 3), (0, 1)))
        v = shifts(np.repeat((z*x.conj())[:, None], 4, axis=1))
        np.testing.assert_allclose(np.median(v, (0, 1)), [3., 4.], atol=.1)

    def test_zero_power(self):
        q = np.zeros((49, 4, 65, 33), 'complex64')
        np.testing.assert_array_equal(shifts(q), np.zeros((49, 4, 2)))
        _, modes = group_motion(np.zeros((2, 49, 4, 2), 'f'))
        np.testing.assert_array_equal(modes, 0.)
        i, j = extremes(modes)
        self.assertNotEqual(i, j)

    def test_most_different_pair(self):
        modes = np.zeros((4, 49, 2), 'f')
        modes[1, :, 0] = 4.
        modes[2, :, 0] = -5.
        self.assertEqual(extremes(modes), (1, 2))
        modes[3, 0] = np.nan
        with self.assertRaises(ValueError):
            extremes(modes)

    def test_constant_decode(self):
        x = np.full((6, 512, 512, 3), 121, 'u1')
        result = decode(x, np.zeros((4, 49, 2), 'f'), lambda a: a)
        np.testing.assert_array_equal(result, x)