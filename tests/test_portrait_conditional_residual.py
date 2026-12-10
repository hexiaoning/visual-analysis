from unittest import TestCase

import numpy as np
from portrait_conditional_residual import fit_residual_heads, residual_predictions


class ConditionalResidualTest(TestCase):
    def test_one_observed_vector_predicts_two_different_sources(self):
        features = np.linspace(-1, 1, 60)[:, None]
        offset = 1.0 + 0.3 * features
        midpoint = 0.6 * features
        targets = np.stack((midpoint + offset, midpoint - offset), axis=1)
        targets[::2] = targets[::2, ::-1]
        shared, variants = fit_residual_heads(features, targets, axis_count=1, penalty=0.1)
        test = np.array([[-0.4], [0.8]])
        predicted = residual_predictions(test, shared, variants).squeeze(axis=-1)
        expected = np.column_stack((0.6 * test[:, 0] - 1.0 - 0.3 * test[:, 0],
                                    0.6 * test[:, 0] + 1.0 + 0.3 * test[:, 0]))
        np.testing.assert_allclose(predicted[:, [1, 2]].min(axis=1), expected[:, 0], atol=0.02)
        np.testing.assert_allclose(predicted[:, [1, 2]].max(axis=1), expected[:, 1], atol=0.02)
