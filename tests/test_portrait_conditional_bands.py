"""Regression checks for image-only detail filters."""
import unittest

import numpy as np

from scripts import portrait_conditional_bands as filters


class ConditionalBandTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(741)
        self.observed = rng.uniform(.2, .8, (24, 28, 3)).astype(np.float32)
        self.base = self.observed * .95
        self.anchor = self.observed * 1.05
        self.kernel = np.ones((3, 3), np.float32) / 9
        self.design = filters.bands(self.observed, self.base, self.anchor, self.kernel)

    def test_constant_field_and_correct_dc(self):
        image = np.full_like(self.anchor, .5)
        light, color = filters.bands(image, image, image, self.kernel)
        np.testing.assert_allclose(light, 0., atol=3.e-5)
        np.testing.assert_allclose(color, 0., atol=1.e-6)

    def test_color_residual_preserves_gray_axis(self):
        gray = np.repeat(self.observed[:, :, :1], 3, axis=2)
        _, color = filters.bands(gray, gray*.95, gray*1.05, self.kernel)
        np.testing.assert_allclose(color, 0., atol=2.e-6)
        np.testing.assert_allclose(self.design[1].sum(axis=2), 0., atol=2.e-5)

    def test_transfer_of_identity_camera(self):
        identity = np.ones((1, 1), np.float32)
        light, color = filters.bands(self.observed, self.base, self.anchor, identity)
        full = light + color
        recovered = full[..., 4] + full[..., 16]
        np.testing.assert_allclose(recovered, (self.observed-self.anchor)/1.0001, atol=2.e-6)

    def test_regression_reduces_residual_and_preserves_target_order(self):
        targets = [self.observed, self.base]
        m = filters.sample(self.design, self.anchor, targets, border=2)
        weights = filters.fit(m)
        paired = filters.estimate(self.design, self.anchor, weights)
        expected = np.stack(targets, axis=-1)
        self.assertLess(float(np.mean((paired-expected)**2)),
                        float(np.mean((self.anchor[..., None]-expected)**2))*.01)
        rev = filters.sample(self.design, self.anchor, targets[::-1], border=2)
        np.testing.assert_allclose(filters.fit(rev), weights[..., ::-1], atol=1.e-5)

    def test_training_statistics_can_be_accumulated(self):
        m = filters.sample(self.design, self.anchor, [self.observed, self.base])
        np.testing.assert_allclose(filters.fit(m+m), filters.fit(m))
        no_information = filters.fit(np.zeros_like(m))
        np.testing.assert_array_equal(no_information, 0.)

    def test_balanced_prediction_invariant_to_output_order(self):
        m = filters.sample(self.design, self.anchor, [self.observed, self.base])
        weights = filters.fit(m)
        def proposal(coefs):
            return filters.disk_proposal(self.observed, self.base, self.anchor, self.kernel,
                                         coefs, lambda center: np.ones_like(center)*.02)
        center = filters.estimate(self.design, self.anchor, weights).mean(axis=-1)
        np.testing.assert_allclose(proposal(weights), center+.01)
        np.testing.assert_allclose(proposal(weights[..., ::-1]), center+.01,
                                   rtol=0., atol=np.finfo(np.float32).eps)

    def test_invalid_apertures_fail_before_estimation(self):
        for invalid in (np.ones((2, 2))/4., self.kernel*2., np.eye(3)*np.nan,
                        np.array([[0., .25, .75]]), np.array([[-1., 3., -1.]])):
            with self.assertRaises(ValueError):
                filters.bands(self.observed, self.base, self.anchor, invalid)

    def test_malformed_fit_and_projection(self):
        with self.assertRaises(ValueError):
            filters.sample(self.design, self.anchor, [self.base]*2, border=12)
        with self.assertRaises(ValueError):
            filters.fit(np.zeros((2, 26, 26)), penalty=-1.)
        with self.assertRaises(ValueError):
            filters.estimate(self.design, self.anchor, np.zeros((2, 22, 2)))
        with self.assertRaises(ValueError):
            filters.disk_proposal(self.observed, self.base, self.anchor, self.kernel,
                                  np.zeros((2, 24, 2)), lambda img: img[:1])


if __name__ == '__main__':
    unittest.main()
