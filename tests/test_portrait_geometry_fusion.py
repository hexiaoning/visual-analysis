import unittest

import numpy as np

from portrait_geometry_fusion import fit_landmark_fusion, fuse_portrait_landmarks


class PortraitGeometryFusionTests(unittest.TestCase):
    def test_fusion_learns_a_different_region_weight_under_clipping(self):
        learned = np.zeros((4, 98, 2))
        detected = np.full_like(learned, 10.)
        visibility = np.array([0., 0., 1., 1.])
        truth = np.full_like(learned, 2.)
        truth[2:, 60:76] = 8.
        truth[2:, 96:98] = 8.
        weights = fit_landmark_fusion(learned, detected, truth, visibility, prior=.5, shrinkage=.001)
        combined = fuse_portrait_landmarks(learned, detected, visibility, weights)
        np.testing.assert_allclose(combined, truth, atol=.005)
        np.testing.assert_array_equal(weights[:, 96], weights[:, 67])

    def test_fusion_retains_prior_when_models_agree(self):
        same = np.ones((3, 98, 2))
        weights = fit_landmark_fusion(same, same, same * 5, [.1, .5, .9], prior=.3)
        np.testing.assert_allclose(weights, .3)
        np.testing.assert_array_equal(fuse_portrait_landmarks(same, same, [.1, .5, .9], weights), same)
