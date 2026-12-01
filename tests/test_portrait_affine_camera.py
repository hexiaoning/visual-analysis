from fractions import Fraction
import unittest

import numpy as np

from portrait_affine_camera import (
    ChannelAffineCamera, fit_photometric_cameras, fit_protected_colour_camera, inverse_replay_rms,
)
from portrait_curved_preimage import project_curved_preimage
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

    def test_colour_fit_keeps_locks_and_reduces_chroma_on_a_known_cast(self):
        ramp = np.arange(32, 208, 11, dtype=np.uint8).reshape(4, 4)
        colors = np.stack((ramp, np.flipud(ramp), np.fliplr(ramp)), axis=-1)
        draft = np.repeat(np.repeat(colors, 4, axis=0), 4, axis=1)
        sensor = ChannelAffineCamera(4, (Fraction(6, 5), Fraction(5, 6), Fraction(11, 10)), (-6, 6, 0))
        raw = sensor.forward(draft)
        scalar = BlockMeanCamera(4)
        keep = np.zeros(draft.shape[:2], bool)
        keep[::4, ::4] = True
        fitted = fit_protected_colour_camera(scalar, raw, draft, keep, np.ones(raw.shape[:2]))
        expected = scalar.project_smooth(raw, draft, preserve=keep)
        anchor = fitted.project_smooth(raw, draft, preserve=keep)
        optimized = project_curved_preimage(fitted, raw, draft, anchor, np.ones_like(keep),
                                            preserve=keep, fixed_sums=True)
        np.testing.assert_array_equal(optimized[keep], draft[keep])
        np.testing.assert_array_equal(fitted.forward(optimized), raw)
        np.testing.assert_array_equal(fitted.blocks(optimized).sum(axis=1), fitted.blocks(anchor).sum(axis=1))

        def correction_energy(image):
            delta = image.astype(np.float32)-draft
            return np.mean(np.square(delta-delta.mean(axis=2, keepdims=True)))

        self.assertLess(correction_energy(optimized), .5*correction_energy(expected))

    def test_fully_locked_section_keeps_the_original_camera(self):
        scalar = BlockMeanCamera(2, Fraction(6, 5), -3)
        draft = np.arange(120, dtype=np.uint8).reshape(4, 10, 3)
        raw = scalar.forward(draft)
        fitted = fit_protected_colour_camera(scalar, raw, draft, np.ones(draft.shape[:2], bool),
                                               np.ones(raw.shape[:2]))
        self.assertEqual(fitted.gains, (scalar.gain,)*3)
        self.assertEqual(fitted.offsets, (scalar.offset,)*3)
        self.assertTrue(fitted.contains(raw, draft))

    def test_infeasible_initial_lock_is_rejected(self):
        draft = np.zeros((2, 2, 3), np.uint8)
        raw = np.full((1, 1, 3), 255, np.uint8)
        with self.assertRaisesRegex(ValueError, "starting camera cannot"):
            fit_protected_colour_camera(BlockMeanCamera(2), raw, draft, np.ones((2, 2), bool),
                                           np.ones((1, 1)))

    def test_wider_grid_handles_a_colour_cast_outside_the_local_range(self):
        values = np.arange(60, 172, 7, dtype=np.uint8).reshape(4, 4)
        colors = np.stack((values, np.rot90(values), np.flipud(values)), axis=-1)
        draft = np.repeat(np.repeat(colors, 4, axis=0), 4, axis=1)
        sensor = ChannelAffineCamera(4, (Fraction(3, 2), Fraction(5, 7), Fraction(7, 5)), (-14, 13, -12))
        raw = sensor.forward(draft)
        weights = np.ones(raw.shape[:2])
        base = BlockMeanCamera(4)
        keep = np.zeros(draft.shape[:2], dtype=bool)
        keep[1::4, ::4] = True
        short = fit_protected_colour_camera(base, raw, draft, keep, weights)
        wide = fit_protected_colour_camera(base, raw, draft, keep, weights,
                                           gain_ratio=Fraction(8, 5), offset_radius=16)
        self.assertTrue(any(not Fraction(5, 6) <= g <= Fraction(6, 5) for g in wide.gains))
        self.assertLess(inverse_replay_rms(raw, colors, weights, wide),
                        .5*inverse_replay_rms(raw, colors, weights, short))
        result = wide.project_smooth(raw, draft, preserve=keep)
        np.testing.assert_array_equal(result[keep], draft[keep])
        np.testing.assert_array_equal(wide.forward(result), raw)
