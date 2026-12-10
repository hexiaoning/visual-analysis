from itertools import product
from unittest import TestCase

import numpy as np

from portrait_categorical_domain import classify, pack_states


def direct(center, offsets, residual, responses, error, peak, energy):
    states = []
    for address in product(*(range(len(group)) for group in offsets)):
        pixels = center + sum(group[k] for group, k in zip(offsets, address))
        nominal = residual + sum(group[k] for group, k in zip(responses, address))
        lower = np.maximum(np.abs(nominal) - error, 0).tolist()
        upper = (np.abs(nominal) + error).tolist()
        if np.any((pixels < 0) | (pixels > 255)) or max(lower) > peak or sum(x * x for x in lower) > energy:
            states.append(0)
        elif max(upper) <= peak and sum(x * x for x in upper) <= energy:
            states.append(1)
        else:
            states.append(2)
    return states


class CategoricalDomainTest(TestCase):
    def test_exhaustive_controls_with_calibration_and_large_signed_response(self):
        rng = np.random.default_rng(334054)
        all_states = set()
        for scale in (1, 1 << 39):
            for _ in range(40):
                sizes = (2, 3, 4)
                center = rng.choice([0, 4, 253, 255, 128], size=5)
                offsets = [rng.integers(-3, 4, (size, 5)) for size in sizes]
                residual = scale * rng.integers(-3, 4, 7)
                response = [scale * rng.integers(-3, 4, (size, 7)) for size in sizes]
                error = scale * rng.integers(0, 3, 7)
                peak, energy = 7 * scale, 85 * scale**2
                expected = direct(center, offsets, residual, response, error, peak, energy)
                actual = classify(center, offsets, residual, response, error, peak, energy, batch=5)
                self.assertEqual(actual.tolist(), expected)
                all_states.update(expected)
        self.assertEqual(all_states, {0, 1, 2})

    def test_inclusive_sensor_limits_and_singleton_group(self):
        center = np.array([0, 255], np.int64)
        offsets = [np.array([[0, 0], [0, 1], [1, -1]], np.int64)]
        residual = np.array([3, -4], np.int64)
        response = [np.array([[0, 0], [0, 0], [1, 0]], np.int64)]
        states = classify(center, offsets, residual, response, np.zeros(2, np.int64), 4, 25)
        self.assertEqual(states.tolist(), [1, 0, 0])
        singleton = classify(center, [offsets[0][:1]], residual, [response[0][:1]], np.zeros(2, np.int64), 4, 25)
        self.assertEqual(singleton.tolist(), [1])

    def test_state_archive_byte_order_and_padding(self):
        states = np.array([0, 1, 2, 1, 2, 0, 1], np.uint8)
        self.assertEqual(pack_states(states), bytes([0b01100100, 0b00010010]))
