import unittest

import numpy as np

from portrait_detail_controls_999 import compare


class ControlsTest(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(128).normal(size=(3, 512, 512)).astype('f')
        self.mask = np.ones((512, 512), 'uint8')

    def test_translation(self):
        b = np.roll(self.a, (2, -2), axis=(1, 2))
        self.assertFalse(compare(b, self.a, self.mask, 0)['passed'])
        result = compare(b, self.a, self.mask)
        self.assertEqual(result['shifts'], [(-2, 2)]*4)
        self.assertTrue(result['passed'])

    def test_missing_texture(self):
        b = self.a.copy()
        b[0] = 0
        self.assertFalse(compare(b, self.a, self.mask)['passed'])

    def test_ignore_high_band_for_alignment(self):
        b = self.a.copy()
        b[0] = np.roll(b[0], 4, axis=1)
        result = compare(b, self.a, self.mask)
        self.assertEqual(result['shifts'], [(0, 0)]*4)
        self.assertFalse(result['passed'])

    def test_insufficient_support(self):
        self.mask[:, :256] = 0
        self.assertIsNone(compare(self.a, self.a, self.mask))
        with self.assertRaises(ValueError):
            compare(self.a, self.a, self.mask, -1)