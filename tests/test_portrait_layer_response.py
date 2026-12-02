import unittest

import numpy as np

from portrait_layer_response import compose_group_styles, fit_layer_response, predict_layer_response


class PortraitLayerResponseTests(unittest.TestCase):
    def test_group_composition_preserves_both_layer_order_and_batch(self):
        styles = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
        mixed = compose_group_styles(styles, (2, 1, 2))
        np.testing.assert_array_equal(mixed, styles[:, [0, 0, 1, 2, 2]])
        with self.assertRaises(ValueError):
            compose_group_styles(styles, (2, 1))

    def test_ridge_recovers_measured_group_change_and_respects_zero_swap(self):
        difference = np.array([[2., 1., -2.], [2., -1., 2.], [2., 1., -2.], [2., -1., 2.]])
        positions = np.array([[-1.], [-1.], [1.], [1.]])
        expected = difference * [.5, .5, 1.2] + positions * [1., -2., 4.]
        factor, weights = fit_layer_response(difference, expected, positions, (2, 1), penalty=.001)
        np.testing.assert_allclose(factor, [.5, .5, 1.2])
        np.testing.assert_allclose(predict_layer_response(difference, positions, factor, weights), expected,
                                   atol=.005)
        np.testing.assert_array_equal(predict_layer_response(np.zeros((1, 3)), [[0.]], factor, weights),
                                       np.zeros((1, 3)))
        with self.assertRaises(ValueError):
            predict_layer_response(difference, positions, factor, np.empty((2, 3)))
