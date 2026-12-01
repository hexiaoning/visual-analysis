from fractions import Fraction
import unittest

import numpy as np

from portrait_affine_camera import ChannelAffineCamera, fit_photometric_cameras, inverse_replay_rms
from portrait_preimage import BlockMeanCamera


class PortraitAffineCameraTests(unittest.TestCase):
    def test_forward_and_projection_with_clipped_affine_channels(self):
        rng = np.random.default_rng(45828)
        picture = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
        proposal = rng.integers(0, 256, picture.shape, dtype=np.uint8)
        gains = (Fraction(6, 5), Fraction(3, 2), Fraction(7, 8))
        offsets = (-35, 28, -13)
        camera = ChannelAffineCamera(3, gains, offsets)
        averages = picture.reshape(4, 3, 4, 3, 3).sum(axis=(1, 3), dtype=np.int64)
        expected = np.zeros((4, 4, 3), np.uint8)
        for index, value in np.ndenumerate(averages):
            channel = index[-1]
            code = Fraction(int(value), 9)*gains[channel] + offsets[channel]
            expected[index] = np.clip(int((code+Fraction(1, 2))//1), 0, 255)
        np.testing.assert_array_equal(camera.forward(picture), expected)
        result = camera.project_smooth(expected, proposal)
        np.testing.assert_array_equal(camera.forward(result), expected)

    def test_fitted_colour_cameras_reduce_source_correction(self):
        ramp = np.arange(27, 235, 13, dtype=np.uint8).reshape(4, 4)
        means = np.stack((ramp, np.flipud(ramp), np.fliplr(ramp)), axis=-1)
        sharp = np.repeat(np.repeat(means, 4, axis=0), 4, axis=1)
        capture = ChannelAffineCamera(4, (Fraction(9, 8), Fraction(9, 10), Fraction(21, 20)), (-9, 7, 2))
        observed = capture.forward(sharp)
        weights = np.ones(observed.shape[:2])
        nearest, coloured = fit_photometric_cameras(observed, means, weights, scale=4, initial_gain=Fraction(1))
        initial = ChannelAffineCamera(4, (Fraction(1),)*3, (0,)*3)
        initial_error = inverse_replay_rms(observed, means, weights, initial)
        common_error = inverse_replay_rms(observed, means, weights, nearest)
        colour_error = inverse_replay_rms(observed, means, weights, coloured)
        self.assertLess(colour_error, .5 * min(initial_error, common_error))
        np.testing.assert_array_equal(coloured.forward(coloured.project_smooth(observed, sharp)), observed)

    def test_shared_affine_and_scalar_integer_projection_agree(self):
        original = np.arange(108, dtype=np.uint8).reshape(6, 6, 3) * 2
        proposal = np.flipud(original).copy()
        scalar = BlockMeanCamera(2, Fraction(7, 6), -11)
        affine = ChannelAffineCamera(2, (scalar.gain,)*3, (scalar.offset,)*3)
        observed = scalar.forward(original)
        np.testing.assert_array_equal(affine.forward(original), observed)
        np.testing.assert_array_equal(affine.project_smooth(observed, proposal), scalar.project_smooth(observed, proposal))
