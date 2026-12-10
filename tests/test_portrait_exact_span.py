from fractions import Fraction
from unittest import TestCase

import numpy as np

from portrait_exact_span import squared_residuals


class ExactSpanTest(TestCase):
    def test_dependent_rows_do_not_change_the_affine_residual(self):
        directions = [[1, 2, 0], [2, 4, 0], [0, 0, 0]]
        targets = [[1, 0, 0], [3, 6, 2], [2, 4, 0]]
        result = squared_residuals(directions, targets)
        self.assertEqual(result.rank, 1)
        self.assertEqual(result.target_energies, (1, 49, 20))
        self.assertEqual(result.residual_energies, (Fraction(4, 5), Fraction(4), Fraction(0)))

    def test_pivot_zero_between_two_independent_directions(self):
        result = squared_residuals([[1, 2, 0], [4, 8, 0], [0, 0, 1]], [[3, 1, 5]])
        self.assertEqual(result.rank, 2)
        self.assertEqual(result.residual_energies, (Fraction(5),))

    def test_large_integer_gram_sums_do_not_wrap(self):
        k = 1 << 40
        result = squared_residuals([[k, k, 0], [0, 0, 0]], [[k, 0, k]])
        self.assertEqual(result.rank, 1)
        self.assertEqual(result.residual_energies, (Fraction(3 * k * k, 2),))
