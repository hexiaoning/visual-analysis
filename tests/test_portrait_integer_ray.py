from unittest import TestCase

import numpy as np

from portrait_integer_ray import certified_interval


class IntegerRayTest(TestCase):
    def test_interval_matches_exhaustive_positive_sensor_cases(self):
        rng = np.random.default_rng(335054)
        for scale in (1, 1 << 34):
            for _ in range(32):
                center = rng.integers(40, 220, 6, dtype=np.int64)
                direction = rng.integers(-8, 9, 6, dtype=np.int64)
                direction[0] = 2
                lo = scale * rng.integers(0, 8, (9, 6), dtype=np.int64)
                hi = lo + rng.integers(0, 3, (9, 6), dtype=np.int64)
                target = lo @ center + scale * rng.integers(-20, 21, 9, dtype=np.int64)
                lower = lo @ center - target
                upper = hi @ center - target
                peak = int(np.maximum(np.abs(lower), np.abs(upper)).max()) + 110 * scale
                cap = sum(int(q) ** 2 for q in np.maximum(np.abs(lower), np.abs(upper))) + (130 * scale) ** 2
                expected = []
                for step in range(-255, 256):
                    photo = center + step * direction
                    if np.any((photo < 0) | (photo > 255)):
                        continue
                    bound = np.maximum(np.abs(lo @ photo - target), np.abs(hi @ photo - target))
                    if bound.max() <= peak and sum(int(q) ** 2 for q in bound) <= cap:
                        expected.append(step)
                actual = certified_interval(center, direction, lower, upper, lo @ direction, hi @ direction, peak, cap)
                self.assertEqual(list(range(actual[0], actual[1] + 1)), expected)

    def test_bounds_can_be_tight_at_zero(self):
        center = np.array([100, 90], np.int64)
        direction = np.array([1, -1], np.int64)
        lower = np.array([-2, -2], np.int64)
        upper = np.array([2, 2], np.int64)
        slope = np.array([1, -1], np.int64)
        self.assertEqual(certified_interval(center, direction, lower, upper, slope, slope, 2, 8), (0, 0))

    def test_bad_center_is_rejected(self):
        center = np.array([100], np.int64)
        direction = np.array([1], np.int64)
        self.assertRaises(ValueError, certified_interval, center, direction, center, center, direction, direction, 99, 10000)
