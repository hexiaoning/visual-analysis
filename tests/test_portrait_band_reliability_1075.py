import unittest

import numpy as np

from portrait_band_reliability_1075 import train, render


class BandReliability(unittest.TestCase):
    def test_unsupported(self):
        with self.assertRaises(ValueError):
            train([(np.zeros((5, 512, 512), 'uint8'), np.zeros((512, 512)))])

    def test_constant(self):
        q = np.full((512, 512, 3), 84, 'uint8')
        bank = np.zeros((25, 6), 'f')
        np.testing.assert_array_equal(render(q, q, bank, 1.), q)
        with self.assertRaises(ValueError):
            render(q, q, bank, 1.5)

    def test_reference_order(self):
        frames = np.random.default_rng(75).integers(256, size=(5, 512, 512), dtype='uint8')
        v = np.ones((512, 512), 'f')
        a = train([(frames, v)])
        b = train([(frames[[0, 4, 3, 2, 1]], v)])
        np.testing.assert_allclose(a, b, atol=.0001)
        x, y = [np.repeat(z[..., None], 3, axis=2) for z in frames[:2]]
        self.assertGreater(render(x, y, a, 1.).std(), render(x, y, a, 0.).std())

    def test_reallocation(self):
        bank = np.zeros((25, 6), 'f')
        bank[-1, ::2] = 4.
        x = np.random.default_rng(3).integers(100, 151, size=(512, 512, 3), dtype='uint8')
        y = np.full_like(x, 128)
        out = render(x, y, bank, 0., conserve=True)
        self.assertGreater(out.std(), 1.)
        np.testing.assert_array_equal(render(y, y, bank, 0., conserve=True), y)