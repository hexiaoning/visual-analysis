from unittest import TestCase

import numpy as np

from portrait_local_blend import blend_codes, global_blend_conflict


class LocalBlendTest(TestCase):
    def test_exact_per_pixel_ties(self):
        first = np.array([0, 1, 11, 10], dtype=np.uint8)
        second = np.array([1, 2, 10, 11], dtype=np.uint8)
        np.testing.assert_array_equal(blend_codes(first, second, np.ones(4, dtype=int), 2),
                                      [0, 2, 10, 10])

    def test_rejects_all_real_uniform_mixes_from_signed_channel_constraints(self):
        first = np.array([25, 180, 10, 100], dtype=np.uint8)
        second = np.array([25, 20, 210, 100], dtype=np.uint8)
        candidate = blend_codes(first, second, np.array([1, 1, 6, 3]), 8)
        self.assertEqual(global_blend_conflict(first, second, candidate), (2, 1))
        for numerator in range(32):
            uniform = blend_codes(first, second, numerator, 31)
            self.assertIsNone(global_blend_conflict(first, second, uniform))

    def test_out_of_range_amount_is_rejected(self):
        samples = np.array([1, 2], dtype=np.uint8)
        with self.assertRaises(ValueError):
            blend_codes(samples, samples, np.array([1, -1]), 31)
