import unittest

import numpy as np

from portrait_local_filter import local_interval_bound


def reflected_bound(reference, lower, upper):
    distance = np.maximum(
        np.abs(reference.astype(np.int16) - lower),
        np.abs(reference.astype(np.int16) - upper),
    ).max(axis=2)
    padded = np.pad(distance, 2, mode="reflect")
    return np.max(np.lib.stride_tricks.sliding_window_view(padded, (5, 5)), axis=(2, 3))


class LocalFilterTests(unittest.TestCase):
    def test_matches_full_filter_at_every_border(self):
        for row, column in ((0, 0), (0, 17), (19, 17), (19, 0), (8, 7), (5, 17)):
            with self.subTest(row=row, column=column):
                reference = np.full((20, 18, 3), 60, dtype=np.uint8)
                high = reference.copy()
                high[row, column, 1] = 90
                full = reflected_bound(reference, reference, high)
                calls = []

                def traced(a, b, c):
                    calls.append(a.shape[:2])
                    return reflected_bound(a, b, c)

                actual = local_interval_bound(reference, reference, high, 2, traced)
                np.testing.assert_array_equal(actual, full)
                self.assertLess(calls[0][0] * calls[0][1], 20 * 18)

    def test_identical_views_need_no_filter(self):
        image = np.ones((2, 3, 3), dtype=np.uint8)

        def not_called(*_args):
            self.fail("identical neighborhoods should produce zero error")

        np.testing.assert_array_equal(local_interval_bound(image, image, image, 2, not_called), 0)

    def test_dense_and_asymmetric_intervals(self):
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        lower = image - 3
        upper = image - 1
        np.testing.assert_array_equal(
            local_interval_bound(image, lower, upper, 2, reflected_bound),
            reflected_bound(image, lower, upper),
        )
        with self.assertRaises(ValueError):
            local_interval_bound(image, upper, lower, 2, reflected_bound)
