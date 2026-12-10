from itertools import product
from unittest import TestCase

from portrait_separable_budget import SeparableBudget, maximize_measure


class SeparableBudgetTest(TestCase):
    def test_addresses_match_exhaustive_signed_integer_costs(self):
        w = 1 << 74
        groups = [[0, 2*w, -2*w], [0, w, w, -3*w], [-w, 0, 4*w], [0, -2*w]]
        for budget in (-8*w, -3*w, 0, 3*w, 10*w):
            with self.subTest(budget=budget):
                choices = list(product(*(range(len(group)) for group in groups)))
                expected = [item for item in choices
                            if sum(group[digit] for group, digit in zip(groups, item)) <= budget]
                catalogue = SeparableBudget(groups, budget)
                self.assertEqual(catalogue.count, len(expected))
                self.assertEqual([catalogue.decode(i) for i in range(catalogue.count)], expected)
                self.assertEqual([catalogue.encode(item) for item in expected], list(range(len(expected))))
                self.assertRaises(ValueError, catalogue.decode, catalogue.count)
                for invalid in set(choices)-set(expected):
                    self.assertRaises(ValueError, catalogue.encode, invalid)

    def test_no_regional_choices_can_still_address_the_anchor(self):
        self.assertEqual(SeparableBudget([], 0).decode(0), ())
        self.assertEqual(SeparableBudget([], -1).count, 0)
        self.assertRaises(ValueError, SeparableBudget, [[0], []], 1)

    def test_maximum_measure_can_compensate_a_cost_with_a_later_region(self):
        costs = [[0, 10, 9, 8], [0, -12, -6], [0, 6]]
        measures = [[3, 17, 8, 12], [9, 1, 9], [2, 12]]
        for budget in range(-14, 22):
            try_all = []
            for choice in product(range(4), range(3), range(2)):
                if sum(c[i] for c, i in zip(costs, choice)) <= budget:
                    try_all.append(sum(v[i] for v, i in zip(measures, choice)))
            with self.subTest(budget=budget):
                result = maximize_measure(costs, measures, budget)
                if try_all:
                    score, digits = result
                    self.assertEqual(score, max(try_all))
                    self.assertLessEqual(sum(c[i] for c, i in zip(costs, digits)), budget)
                    self.assertEqual(sum(v[i] for v, i in zip(measures, digits)), score)
                else:
                    self.assertIsNone(result)

    def test_disjoint_sensor_responses_spend_one_shared_energy_budget(self):
        baseline = (3, 0, -2, 1)
        energy_limit = sum(value**2 for value in baseline)
        left = [(3, 0), (0, 1), (3, 4)]
        right = [(-2, 1), (3, 2), (1, 1)]
        original = (sum(x**2 for x in baseline[:2]), sum(x**2 for x in baseline[2:]))
        costs = [[sum(value**2 for value in choice)-base for choice in group]
                 for group, base in zip((left, right), original)]
        catalogue = SeparableBudget(costs, 0)
        expected = [(i, j) for i, j in product(range(3), repeat=2)
                    if sum(value**2 for value in (*left[i], *right[j])) <= energy_limit]
        self.assertIn((1, 1), expected)
        self.assertNotIn((0, 1), expected)
        self.assertEqual([catalogue.decode(i) for i in range(catalogue.count)], expected)
