from unittest import TestCase

import numpy as np
from portrait_camera_warp import bilinear_camera_warp


class PortraitCameraWarpTest(TestCase):
    def test_half_pixel_transport_matches_manual_positions_and_integer_csr(self):
        field = np.zeros((3, 4, 2))
        field[..., 0] = -.5
        warp = bilinear_camera_warp(field, bins=8)
        locations = np.repeat(np.arange(4)[None, :], 3, axis=0)
        rgb = np.repeat(locations.ravel()[:, None], 3, axis=1).astype(np.int64)
        expected = np.tile(np.array([.5, .5, 1.5, 2.5])[:, None], (3, 3))
        np.testing.assert_array_equal(warp.matrix@rgb, warp.gathered(rgb))
        np.testing.assert_array_equal(warp.gathered(rgb)/warp.denominator, expected)
        np.testing.assert_array_equal(np.asarray(warp.matrix.sum(axis=1)).ravel(), warp.denominator)

    def test_blended_composed_optics_are_equal_to_staged_native_sums(self):
        field = np.zeros((2, 2, 2))
        field[..., 1] = .25
        first = bilinear_camera_warp(field, bins=16)
        second = bilinear_camera_warp(-field, bins=16)
        observed = bilinear_camera_warp(np.roll(field, 1, axis=-1), bins=16)
        pixels = np.arange(12).reshape(4, 3)
        net = observed.matrix@first.matrix + observed.matrix@second.matrix
        staged = observed.gathered(first.gathered(pixels)+second.gathered(pixels))
        np.testing.assert_array_equal(net@pixels, staged)
