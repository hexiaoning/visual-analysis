import unittest

import numpy as np

from portrait_paired_codes import offsets


class PairedCodesTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(859).normal(size=(9, 3, 16, 512)).astype('f')
        self.code = self.x[0, 0]

    def test_reversal_and_pair_center(self):
        a = offsets(self.x, self.code)
        b = offsets(self.x[:, [0, 2, 1]], self.code)
        self.assertEqual(a.shape, (4, 16, 512))
        for point in a:
            self.assertLess(np.min(np.mean((point-b)**2, axis=(1, 2))), 1.e-6)
        np.testing.assert_allclose(a[0]+a[1], a[2]+a[3], atol=1.e-6)
        self.assertGreater(np.std(a[0]-a[1]), .1)

    def test_no_artificial_variation(self):
        self.x[:, 1:] = self.x[:, :1]
        np.testing.assert_array_equal(offsets(self.x, self.code), 0.)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            offsets(self.x, self.code, -1.)
        self.x[0, 1, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            offsets(self.x, self.code)
