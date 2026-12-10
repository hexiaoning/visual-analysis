from unittest import TestCase

import numpy as np

from portrait_paired_prior import camera_conditioned_directions, fit_midpoint, midpoint_prediction, paired_directions


class PairedPriorTest(TestCase):
    def test_weights_condition_the_retained_visual_direction(self):
        diffs = np.array([[2., 0.], [2., 0.], [0., 4.], [0., 4.]])
        near_horizontal = np.array([1., 2., 0., 0.])
        near_vertical = np.array([0., 0., 1., 1.])
        np.testing.assert_allclose(paired_directions(diffs, near_horizontal, 1), [[2., 0.]])
        np.testing.assert_allclose(paired_directions(diffs, near_vertical, 1), [[0., 4.]])
        swapped = diffs * np.array([1, -1, -1, 1])[:, None]
        np.testing.assert_allclose(paired_directions(diffs, np.ones(4), 2),
                                   paired_directions(swapped, np.ones(4), 2))

    def test_midpoint_predictor_preserves_a_constant_appearance_center(self):
        features = np.arange(10., dtype=float).reshape(5, 2)
        values = np.tile(np.array([2., -3.]), (5, 1))
        center, coefficients = fit_midpoint(features, values, .5, .1)
        output = midpoint_prediction(features, features, center, coefficients, .5)
        np.testing.assert_allclose(output, values)

    def test_camera_suppresses_a_visible_prior_mode_and_keeps_a_blur_null_mode(self):
        differences = np.array([[4., 0.], [0., 2.]])
        weights = np.ones(2)
        ordinary = paired_directions(differences, weights, 2)
        updated = camera_conditioned_directions(differences, weights, [[1., 0.]], .2, 2)
        self.assertGreater(np.abs(ordinary[0, 0]), np.abs(ordinary[0, 1]))
        np.testing.assert_allclose(updated[0], [0., np.sqrt(2.)], atol=1.e-12)
        self.assertLess(np.abs(updated[1, 0]), .2)

    def test_zero_camera_leaves_a_rank_deficient_prior_unchanged(self):
        differences = np.array([[2., 0.], [2., 0.]])
        weights = np.ones(2)
        actual = camera_conditioned_directions(differences, weights, [[0., 0.]], .1, 2)
        np.testing.assert_allclose(actual, paired_directions(differences, weights, 2), atol=1.e-12)
