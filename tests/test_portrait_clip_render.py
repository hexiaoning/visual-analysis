import unittest

import numpy as np

from portrait_clip_render import render_clips


class TestClips(unittest.TestCase):
    def test_saturation(self):
        rng = np.random.default_rng(872)
        x = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
        x[0] = [0, 127, 255]
        offsets = rng.standard_normal((8, 30, 40))*400
        result = render_clips(x, offsets)
        self.assertEqual(result.dtype, np.uint8)
        for a, b, c, d in result.astype(int).reshape(2, 4, *x.shape):
            np.testing.assert_array_equal(a+2*b+2*c+d, 6*x.astype(int))
        with self.assertRaises(ValueError):
            render_clips(x, offsets[:7])
        offsets[1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            render_clips(x, offsets)
