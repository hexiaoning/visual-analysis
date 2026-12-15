import unittest
from itertools import product

import numpy as np

from portrait_local_sensor_budget import LocalSensorBudget


class SensorBudgetTests(unittest.TestCase):
    def test_mutually_exclusive_changes_and_overlapping_supports(self):
        budget = LocalSensorBudget([2, 1, 2], 8, 94)
        budget.register('left', [0, 1])
        budget.register('right', [1, 2])
        self.assertTrue(budget.admit('left', [2, 4]))
        self.assertTrue(budget.admit('left', [3, 2]))
        self.assertTrue(budget.admit('right', [2, 2]))
        np.testing.assert_array_equal(budget.envelope, [5, 7, 4])
        self.assertEqual(budget.energy, 90)
        self.assertFalse(budget.admit('right', [3, 2]))
        self.assertFalse(budget.admit('left', [10, 2]))
        np.testing.assert_array_equal(budget.envelope, [5, 7, 4])
        self.assertEqual(budget.energy, 90)

    def test_exhaustive_signed_choices(self):
        rng = np.random.default_rng(769)
        for _ in range(25):
            initial = rng.integers(0, 4, size=8)
            peak = 12
            limit = 490
            budget = LocalSensorBudget(initial, peak, limit)
            rows = []
            for i in range(3):
                support = np.arange(i, i+5)
                budget.register(i, support)
                table = [np.zeros_like(initial)]
                for change in rng.integers(0, 6, size=(4, 5)):
                    if budget.admit(i, change):
                        placed = np.zeros_like(initial)
                        placed[support] = change
                        table.extend([placed, -placed])
                rows.append(table)
            computed = np.zeros_like(initial)
            for choices in product(*rows):
                values = initial + sum(choices)
                computed = np.maximum(computed, np.abs(values))
                self.assertLessEqual(np.abs(values).max(), peak)
                self.assertLessEqual(values @ values, limit)
            np.testing.assert_array_equal(budget.envelope, computed)
            self.assertEqual(budget.energy, computed @ computed)

    def test_large_integer_limits_and_exact_boundary(self):
        edge = 2**63 - 1
        budget = LocalSensorBudget([edge-1], edge, edge**2)
        budget.register(0, [0])
        self.assertFalse(budget.admit(0, [edge]))
        self.assertTrue(budget.admit(0, [1]))
        self.assertEqual(budget.energy, edge**2)
        leaked = budget.envelope
        leaked[:] = 0
        self.assertEqual(budget.envelope[0], edge)

    def test_bad_inputs(self):
        for values, peak, energy in [([], 1, 2), ([-1], 4, 8), ([1.], 3, 4),
                                     ([2], 1, 10), ([2], 2, 3), ([0], 2**63, 8)]:
            with self.assertRaises(ValueError):
                LocalSensorBudget(values, peak, energy)
        budget = LocalSensorBudget([1, 2], 4, 20)
        for bad in ([0, 0], [0, 2], [1, 0], [-1]):
            with self.assertRaises(ValueError):
                budget.register(1, bad)
        budget.register(1, [0])
        with self.assertRaises(ValueError):
            budget.register(1, [1])
        with self.assertRaises(ValueError):
            budget.admit(1, [1, 1])
