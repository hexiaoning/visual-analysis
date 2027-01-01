import unittest

import numpy as np

from portrait_long_959 import consistent, candidates, peak_gate


class PeakTests(unittest.TestCase):
    def test_reverse(self):
        self.assertTrue(consistent([(20, 4, .12), (-21, -3, .08), (20, 4, .09)]))

    def test_drift(self):
        self.assertFalse(consistent([(20, 4, .12), (15, 4, .12), (20, 4, .1)]))

    def test_no_peak(self):
        self.assertFalse(consistent([(15, 0, .2), (15, 0, .05), (15, 0, .1)]))
        self.assertFalse(consistent([(0, 0, 1.)]*3))

    def test_spectral_gate(self):
        drift = [(20, 4, .12), (15, 4, .12), (20, 4, .1)]
        self.assertTrue(peak_gate(drift, .2))
        self.assertFalse(peak_gate(drift, .5))
        self.assertFalse(peak_gate([(20, 4, .05)]*3, 0))
        with self.assertRaises(ValueError):
            peak_gate(drift, -1)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            consistent([(12, 0, np.nan)]*3)

    def test_anchor_and_replay(self):
        y, x = np.mgrid[:512, :512]
        band = 128+50*np.sin(x*.42)+30*np.cos(y*.39)
        source = np.repeat(band[:, :, None], 3, axis=2).astype(np.uint8)
        pics, meta = candidates(source)
        self.assertEqual(meta['ids'][0], 1)
        for i, j in ((0, 2), (1, 4)):
            np.testing.assert_array_equal(pics[j].astype(int)+pics[j+1],
                                          2*pics[i].astype(int))