import unittest

import numpy as np

from scripts.portrait_latent_posterior import (
    adapt_latent_anchors,
    fit_conditional_latent,
    observation_fingerprints,
)


class PortraitLatentPosteriorTests(unittest.TestCase):
    def test_low_frequency_structure_survives_exposure_and_sensor_scale(self):
        image = np.broadcast_to(np.arange(16, dtype=np.uint8)[None, :, None] * 4 + 30, (16, 16, 3))
        first = observation_fingerprints(image[None])[0]
        bright = observation_fingerprints((image * 2)[None])[0]
        high_resolution = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
        high = observation_fingerprints(high_resolution[None])[0]
        np.testing.assert_allclose(first[:95], bright[:95], atol=1.e-6)
        np.testing.assert_allclose(first[:95], high[:95], atol=.005)
        self.assertGreater(bright[-4], first[-4])

    def test_inverse_fits_movement_on_an_unseen_observation(self):
        training = np.array([[-2., 0.], [3., -1.], [1., 2.], [0., 1.], [2., 3.]])
        transform = np.array([[1., 2., 3.], [-1., 5., 0.]])
        offset = np.array([.3, .5, 2.3])
        bias, slope = fit_conditional_latent(training, training @ transform + offset, .00001)
        query = np.array([-1., -2.])
        np.testing.assert_allclose(bias + query @ slope, offset + query @ transform, atol=.0002)

    def test_adaptation_preserves_residual_and_limits_large_anchor_moves(self):
        origin = np.array([[0., 1.], [1., 2.], [3., 4.]])
        residuals = np.array([[4., 7.], [8., 3.], [1., -5.]])
        anchors = origin + residuals
        query = np.array([1., 2.])
        ordinary = adapt_latent_anchors(anchors, origin, query, strength=1., max_rms=10.)
        np.testing.assert_allclose(ordinary, query + residuals)
        limited = adapt_latent_anchors(anchors, origin, query, strength=1., max_rms=.25)
        np.testing.assert_allclose(limited - anchors, [[.25, .25], [0., 0.], [-.25, -.25]])
