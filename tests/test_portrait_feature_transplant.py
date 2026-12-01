import unittest

import numpy as np

from portrait_feature_transplant import feature_grid_transform, transplant_activations


class PortraitFeatureTransplantTests(unittest.TestCase):
    def test_affine_conversion_respects_feature_pixel_centers(self):
        transform = [[1.05, .17, 13.], [-.13, .98, 17.]]
        image = np.array([512., 256.])
        grid = np.array([128., 32.])
        mapped = feature_grid_transform(transform, image, grid)
        p = np.array([3., 5.])
        source = (p + .5) * image / grid - .5
        goal = (np.asarray(transform) @ np.r_[source, 1.] + .5) * grid / image - .5
        np.testing.assert_allclose(mapped @ np.r_[p, 1.], goal)

    def test_donor_shift_changes_only_the_mask_and_handles_channel_tiles(self):
        source = np.arange(65 * 7 * 8, dtype=np.float32).reshape(65, 7, 8)
        base = np.zeros_like(source)
        weights = np.zeros((7, 8), np.float32)
        weights[2:5, 3:7] = 1.
        weights[3, 3] = .25
        actual = transplant_activations(base, source, weights, [[1., 0., 2.], [0., 1., 1.]], match_moments=False)
        np.testing.assert_array_equal(actual[:, weights == 0.], base[:, weights == 0.])
        np.testing.assert_array_equal(actual[:, 2:5, 3:7], source[:, 1:4, 1:5] * weights[2:5, 3:7])

    def test_moment_match_keeps_local_channel_offsets_from_the_anchor(self):
        rng = np.random.default_rng(47019)
        base = rng.standard_normal((3, 12, 10)).astype(np.float32)
        weights = np.zeros(base.shape[1:], dtype=np.float32)
        weights[4:8, 3:8] = .55
        weights[5:7, 4:7] = 1.
        actual = transplant_activations(base, base + 8., weights, [[1., 0., 0.], [0., 1., 0.]])
        # The float32 donor offset is rounded before moment matching.
        np.testing.assert_allclose(actual, base, atol=4.e-6)
