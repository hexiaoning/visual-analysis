import unittest

import numpy as np

from portrait_residual_cover import residual_representatives


class PortraitResidualCoverTests(unittest.TestCase):
    def test_keeps_central_prediction_and_covers_distinct_errors(self):
        values = np.array([[0., 0.], [3., 0.], [3., 0.], [-2., 1.], [90., 90.]])
        result = residual_representatives(values, [1., 2., 2., 1., 0.], 9)
        np.testing.assert_array_equal(result, [[0., 0.], [3., 0.], [-2., 1.]])
        np.testing.assert_array_equal(residual_representatives(values, [1., 2., 2., 1., 0.], 1), [[0., 0.]])

    def test_weighted_refinement_preserves_zero_and_reduces_distortion(self):
        values = np.array([[-4., 0.], [-3., 1.], [-3., 0.], [.10, -.03], [2., 0.], [3., -.5]])
        weights = np.array([1., 2., 5., 9., 3., 1.])

        def distortion(centers):
            nearest = (np.square(values[:, None] - centers[None]).sum(axis=2)).min(axis=1)
            return nearest @ weights

        initial = residual_representatives(values, weights, 3, refinements=0)
        fitted = residual_representatives(values, weights, 3, refinements=3)
        np.testing.assert_array_equal(fitted[0], [0., 0.])
        self.assertLess(distortion(fitted), distortion(initial))
        np.testing.assert_allclose(fitted, residual_representatives(values[::-1], weights[::-1] * 7., 3))

    def test_rejects_missing_mass_and_invalid_limits(self):
        for weights, budget, refinements in (([0.], 2, 0), ([np.nan], 2, 0), ([1.], 0, 0), ([1.], 2, -1)):
            with self.subTest(weights=weights, budget=budget, refinements=refinements):
                with self.assertRaises(ValueError):
                    residual_representatives([[1., 1.]], weights, budget, refinements=refinements)
