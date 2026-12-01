from fractions import Fraction
import unittest

import numpy as np

from portrait_optical_layer import fit_optical_tint, maximize_lens_support, warp_optical_layer
from portrait_preimage import BlockMeanCamera


class PortraitOpticalLayerTests(unittest.TestCase):
    def test_subpixel_matte_keeps_transparent_neighbor_colors_out(self):
        source = np.array([[[20, 40, 60], [250, 251, 252]]], np.uint8)
        matte = np.array([[1, 0]], np.float32)
        alpha, rgb = warp_optical_layer(source, matte, [[1, 0, .5], [0, 1, 0]], (2, 1))
        np.testing.assert_allclose(alpha, .5)
        np.testing.assert_allclose(rgb, np.array([[[10, 20, 30], [10, 20, 30]]], np.float32))

    def test_saturation_and_empty_opacity_allow_neutral_tie_break(self):
        raw = np.array([[[255, 0, 64], [255, 0, 64]]], np.uint8)
        fixed = np.array([[[[210., 0., 40.], [204., 0., 51.2]]]], np.float64)
        opacity = np.array([[[.1, 0.]]], np.float64)
        tint, error = fit_optical_tint(raw, fixed, opacity, [[1, 3]], 1.25, neutral=10.)
        np.testing.assert_allclose(tint, [[10., 4., 108.]])
        np.testing.assert_allclose(error, 0., atol=1.e-10)

    def test_conflicting_codes_match_a_dense_search(self):
        raw = np.array([[[41, 220, 0], [91, 255, 255]]], np.uint8)
        fixed = np.full((2, 1, 2, 3), 30.)
        opacity = np.array([[[.4, .7]], [[.6, .4]]])
        tint, _ = fit_optical_tint(raw, fixed, opacity, [[1, 2]], 1.15)
        trial = np.linspace(0., 255., 10001)[..., None, None, None, None]
        prediction = 1.15 * (fixed + opacity[..., None]*trial)
        lower = np.where(raw == 0, -np.inf, raw-.5)
        upper = np.where(raw == 255, np.inf, raw+.5)
        loss = np.square(prediction - np.clip(prediction, lower, upper))
        winner = np.argmin((loss * np.array([1., 2.])[None, None, None, :, None]).sum(axis=(2, 3)), axis=0)
        np.testing.assert_allclose(tint, trial.ravel()[winner], atol=.027)

    def test_joint_lens_support_uses_one_global_gain(self):
        camera = BlockMeanCamera(2)
        observation = np.repeat(np.array([[[100], [100], [180]]], np.uint8), 3, axis=2)
        proposal = np.full((2, 6, 3), 160, np.uint8)
        requested = np.array([[True, True, True, True, True, True],
                              [True, False, True, False, True, False]])
        gain, kept = maximize_lens_support(camera, observation, proposal, requested)
        np.testing.assert_array_equal(kept[:, :4], requested[:, :4])
        self.assertFalse(kept[:, 4:].any())
        self.assertLess(gain, 1)
        model = BlockMeanCamera(2, gain)
        result = model.project_smooth(observation, proposal, preserve=kept)
        np.testing.assert_array_equal(result[kept], proposal[kept])
        np.testing.assert_array_equal(model.forward(result), observation)

    def test_unchanged_exposure_when_all_requested_lens_pixels_already_fit(self):
        camera = BlockMeanCamera(2, Fraction(4, 3), offset=5)
        photo = np.array([[[0, 255, 49], [4, 255, 183]], [[0, 200, 5], [7, 240, 81]]], np.uint8)
        observed = camera.forward(photo)
        for mask in (np.ones((2, 2), dtype=bool), np.zeros((2, 2), dtype=bool)):
            gain, kept = maximize_lens_support(camera, observed, photo, mask)
            self.assertEqual(gain, camera.gain)
            np.testing.assert_array_equal(kept, mask)

    def test_lens_support_does_not_count_excluded_quantization_endpoint(self):
        camera = BlockMeanCamera(2)
        proposal = np.tile(np.array([[134, 134, 47, 48], [134, 0, 48, 0]], np.uint8)[..., None], (1, 1, 3))
        observation = np.full((1, 2, 3), 100, np.uint8)
        requested = np.array([[True, True, True, True], [True, False, True, False]])
        gain, kept = maximize_lens_support(camera, observation, proposal, requested)
        self.assertEqual(gain, 1)
        self.assertEqual(int(kept.sum()), 3)
        self.assertFalse(kept[:, :2].any())
        np.testing.assert_array_equal(kept[:, 2:], requested[:, 2:])
