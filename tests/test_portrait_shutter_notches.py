import unittest

import numpy as np
from scipy.signal import fftconvolve

from portrait_shutter_notches import estimate, line_path, solve, transfer


class NotchTests(unittest.TestCase):
    def test_analytic_shutter(self):
        fx = np.fft.rfftfreq(576)[None]
        fy = np.fft.fftfreq(576)[:, None]
        path = line_path([7, -4])
        h = transfer(path)
        np.testing.assert_allclose(h, np.sinc(7*fx-4*fy), atol=1.e-6)
        np.testing.assert_allclose(transfer(path+[2, 3]), h, atol=2.e-6)
        accelerated = line_path([10, 5], .8)
        np.testing.assert_allclose(transfer(accelerated[::-1]), transfer(accelerated), atol=2.e-6)
        np.testing.assert_allclose(transfer(-accelerated), transfer(accelerated).conj(), atol=2.e-6)

    def test_known_lengths_and_directions(self):
        rng = np.random.default_rng(14)
        raw = rng.normal(size=(512, 512))
        for length in (5, 9, 13, 17, 23):
            img = fftconvolve(raw, np.ones((1, length))/length, mode='same')
            for src, target in ((img, [length, 0]), (img.T, [0, length])):
                modes = estimate(src)
                self.assertEqual(modes.shape, (3, 3))
                np.testing.assert_allclose(np.abs(modes[0, :2]), target, atol=.01)

    def test_inverse_and_dc(self):
        src = np.random.default_rng(2).normal(128, 10, (512, 512))
        blurred = fftconvolve(src, np.ones((1, 9))/9, mode='same')
        d, e = solve(blurred, [line_path([9, 0])])
        roi = np.s_[32:-32, 32:-32]
        for delta in (d, e):
            self.assertLess((blurred+delta-src)[roi].std(), (blurred-src)[roi].std())
        for delta in solve(np.full((512, 512), 128), [line_path([10, 0])]):
            np.testing.assert_allclose(delta, 0, atol=1.e-4)
        with self.assertRaises(ValueError):
            estimate(src[:200])
        with self.assertRaises(ValueError):
            transfer(np.ones((4, 2))*100)
