from unittest import TestCase

import numpy as np
from portrait_inverse_refinement import refine_inverse


class PortraitInverseRefinementTest(TestCase):
    def test_identity_has_analytic_spatially_weighted_solution(self):
        prior = np.zeros((2, 3, 3))
        raw = np.arange(18).reshape(prior.shape)/18
        penalty = np.array([[.2, .3, .4], [.7, .5, .6]])[..., None]
        result, solved = refine_inverse(prior, raw, lambda x: x, lambda x: x, penalty, 0)
        self.assertTrue(solved)
        np.testing.assert_allclose(result, raw/(1+penalty), atol=0.00001)

    def test_gradient_penalty_includes_both_edges_without_losing_constant_values(self):
        prior = np.zeros((4, 5, 3))
        raw = np.ones_like(prior)
        result, solved = refine_inverse(prior, raw, lambda x: x, lambda x: x, .5, 10.)
        self.assertTrue(solved)
        np.testing.assert_allclose(result, np.full_like(prior, 2/3), atol=0.00001)

    def test_non_symmetric_optical_operator_matches_dense_normal_equations(self):
        matrix = np.array([[.8, .2, 0, 0], [.1, .7, .2, 0], [0, 0, .6, .4], [.1, 0, .1, .8]])
        prior = np.arange(12).reshape(2, 2, 3)/12
        raw = prior[::-1, ::-1].copy()

        def apply(operator, image):
            return (operator @ image.reshape(4, 3)).reshape(prior.shape)

        penalty = .13
        result, solved = refine_inverse(prior, raw, lambda x: apply(matrix, x),
                                         lambda x: apply(matrix.T, x), penalty, 0)
        expected = np.linalg.solve(matrix.T@matrix + penalty*np.eye(4),
                                   matrix.T@raw.reshape(4, 3) + penalty*prior.reshape(4, 3))
        self.assertTrue(solved)
        np.testing.assert_allclose(result.reshape(4, 3), expected, atol=0.00001)
