import unittest

import numpy as np

from portrait_displace_978 import sampling_field, warp
from portrait_polyphase_976 import phase_average


class TestDisplacement(unittest.TestCase):
    def setUp(self):
        self.source = np.repeat(np.arange(24, dtype='uint8')[None, :, None], 3, 2)
        self.source = np.repeat(self.source, 16, 0)
        self.raw = np.zeros((7, 16, 24), 'f')

    def test_no_flow(self):
        self.raw[0] = 1
        out, field = warp(self.source, self.raw)
        np.testing.assert_array_equal(out, np.stack([self.source]*4))
        np.testing.assert_array_equal(field, 0)

    def test_signed_horizontal_motion(self):
        self.raw[5] = np.arctanh(.5)
        out, field = warp(self.source, self.raw)
        np.testing.assert_allclose(field[..., 0], 3., atol=1.e-5)
        np.testing.assert_array_equal(out[:, 0, 9, 0], [6, 8, 10, 12])
        np.testing.assert_array_equal(out[:, 0, 0, 0], [0, 0, 1, 3])
        np.testing.assert_array_equal(out[:, -1, -1, 2], [20, 22, 23, 23])

    def test_reverse(self):
        rng = np.random.default_rng(978)
        self.raw[:] = rng.normal(size=self.raw.shape)
        a, _ = warp(self.source, self.raw)
        self.raw[1:5] = self.raw[1:5][::-1].copy()
        self.raw[5:] *= -1
        b, _ = warp(self.source, self.raw)
        np.testing.assert_array_equal(a, b[::-1])

    def test_phase_channels(self):
        x = self.source[None, None, :, :, 0].astype('f')
        y = phase_average(lambda args: [np.repeat(args[0], 7, 1)], x, channels=7)
        np.testing.assert_array_equal(y, np.repeat(x[0], 7, 0))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            sampling_field(self.raw[:5])
        with self.assertRaises(ValueError):
            warp(self.source[:, :4], self.raw)
        self.raw[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            sampling_field(self.raw)