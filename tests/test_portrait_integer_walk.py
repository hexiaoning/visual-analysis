from unittest import TestCase

import numpy as np
from portrait_integer_walk import SourceState, bound_ray


class IntegerSourceWalkTest(TestCase):
    def test_two_rays_update_the_same_source_and_sensor_coordinates(self):
        lower_map = np.array([[2, 3], [1, 4]], dtype=np.int64)
        upper_map = np.array([[3, 3], [1, 5]], dtype=np.int64)
        target = np.array([75, 80], dtype=np.int64)
        pixels = np.array([12, 14], dtype=np.int64)
        state = SourceState(pixels, lower_map @ pixels - target, upper_map @ pixels - target)

        for direction, fixed_step in ((np.array([1, -1]), -1), (np.array([0, 1]), None)):
            ray = bound_ray(state, direction, lower_map @ direction, upper_map @ direction,
                            peak=30, energy=1000)
            step = ray.last if fixed_step is None else fixed_step
            self.assertNotEqual(step, 0)
            state = ray.at(step)
            np.testing.assert_array_equal(state.lower, lower_map @ state.pixels - target)
            np.testing.assert_array_equal(state.upper, upper_map @ state.pixels - target)
            self.assertRaises(ValueError, ray.at, ray.last + 1)

    def test_coupled_step_keeps_a_constraint_that_blocks_each_pixel(self):
        zero = np.zeros(1, dtype=np.int64)
        state = SourceState(np.array([3, 6], dtype=np.int64), zero, zero)
        single = bound_ray(state, np.array([1, 0]), zero + 1, zero + 1, 0, 0)
        self.assertEqual((single.first, single.last), (0, 0))
        paired = bound_ray(state, np.array([1, -1]), zero, zero, 0, 0)
        self.assertEqual((paired.first, paired.last), (-3, 6))
        np.testing.assert_array_equal(paired.at(paired.last).pixels, [9, 0])
