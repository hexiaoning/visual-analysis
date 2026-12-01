import unittest

import numpy as np

from portrait_optical_layer import fit_optical_tint, warp_optical_layer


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
