import unittest

import numpy as np

from portrait_carrier_1203 import bank, remove_grid, supported_links, tone


class Carrier(unittest.TestCase):
    def test_constant(self):
        x = np.full((512, 512, 3), 118, np.uint8)
        out, peaks = remove_grid(x)
        self.assertFalse(peaks)
        np.testing.assert_array_equal(out, x)
        with self.assertRaises(ValueError):
            remove_grid(x[:30])

    def test_grid_amplitude(self):
        y, x = np.indices((512, 512))
        pattern = 112 + 31*np.sin(2*np.pi*(56*x+3*y)/256)
        image = np.repeat(pattern[..., None], 3, axis=2).astype('u1')
        out, peaks = remove_grid(image)
        self.assertIn((56, 3), peaks)
        self.assertLess(out[40:-40, 40:-40].std(), .2*image.std())
        self.assertLess(abs(out.mean()-image.mean()), 1.)

    def test_variants(self):
        raw = np.full((512,512,3), [22, 21, 77], np.uint8)
        original = raw.copy()
        result = bank(raw, lambda x:x)
        self.assertEqual(result.shape, (3,512,512,3))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(tone(raw, False), raw)

    def test_glare_only_difference(self):
        raw = np.full((512,512,3), 112, np.uint8)
        other = raw.copy()
        for x in (192,320):
            raw[226:254,x-14:x+14] = 250
            other[231:249,x-9:x+9] = 0
        pair = np.stack([np.full_like(raw,112), other])
        self.assertEqual(supported_links(raw, pair, [(0,1)]), [])