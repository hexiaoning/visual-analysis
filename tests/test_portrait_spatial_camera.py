from fractions import Fraction
import unittest

import numpy as np

from portrait_affine_camera import ChannelAffineCamera
from portrait_spatial_camera import SpatialResponseCamera, fit_spatial_camera


class PortraitSpatialCameraTests(unittest.TestCase):
    def test_zero_field_preserves_affine_codes_and_bounds(self):
        gain = Fraction(2**71 + 611, 2**71 - 901)
        gains = (gain, Fraction(7, 6), Fraction(3, 4))
        offsets = (-8, -20, 28)
        rng = np.random.default_rng(318)
        image = rng.integers(0, 256, (18, 27, 3), dtype=np.uint8)
        original = ChannelAffineCamera(3, gains, offsets)
        observed = original.forward(image)
        camera = SpatialResponseCamera(3, gains, offsets, np.zeros(observed.shape, np.int16))

        np.testing.assert_array_equal(camera.forward(image), observed)
        np.testing.assert_array_equal(camera.bounds(observed), original.bounds(observed))

    def test_nonlinear_thresholds_against_exact_rational_comparison(self):
        gains = (Fraction(5, 4), Fraction(11, 9), Fraction(3, 4))
        offsets = (-8, 4, 28)
        rng = np.random.default_rng(141)
        shape = (4, 4, 3)
        field = rng.integers(-170, 171, shape, dtype=np.int16)
        camera = SpatialResponseCamera(2, gains, offsets, field)
        image = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        image[:2, :2] = 0
        image[:2, 2:4] = 255
        counts = image.reshape(4, 2, 4, 2, 3).sum(axis=(1, 3), dtype=np.int64)
        expected = np.zeros(shape, np.uint8)
        for index, blocks in np.ndenumerate(counts):
            c = index[-1]
            source = Fraction(int(blocks), 4)
            offset = Fraction(int(field[index]), 8)
            for code in range(1, 256):
                base = (Fraction(2 * code - 1, 2) - offsets[c]) / gains[c]
                bend = offset * Fraction(4 * (code - 1) * (255 - code), 254**2)
                if source >= base + bend:
                    expected[index] = code
        np.testing.assert_array_equal(camera.forward(image), expected)

        draft = np.roll(image, 1, axis=0)
        restored = camera.project_smooth(expected, draft)
        np.testing.assert_array_equal(camera.forward(restored), expected)
        with self.assertRaises(ValueError):
            SpatialResponseCamera(2, gains, offsets, np.full(shape, 2048))

    def test_bounded_spatial_fit_generalizes_to_held_out_tiles(self):
        rng = np.random.default_rng(415)
        x, y = np.meshgrid((2 * np.arange(20) + 1) / 20 - 1, (2 * np.arange(16) + 1) / 16 - 1)
        field = np.rint(8 * np.stack((10 * x + 8 * y, -12 * x + 6 * x * y, 8 * y + 8 * (x**2 - 1 / 3)), axis=-1))
        field = field.astype(np.int16)
        means = rng.integers(35, 222, (*x.shape, 3), dtype=np.uint8)
        original = means.repeat(3, axis=0).repeat(3, axis=1)
        gains = (Fraction(1),) * 3
        baseline = ChannelAffineCamera(3, gains, (0, 0, 0))
        truth = SpatialResponseCamera(3, gains, (0, 0, 0), field)
        observed = truth.forward(original)
        held = (np.indices(x.shape) // 2).sum(axis=0) % 2 == 0
        fitted = fit_spatial_camera(observed, means, ~held, baseline, shared=False)

        def error(camera):
            return np.abs(camera.forward(original).astype(np.int16) - observed)[held].mean()

        self.assertLess(error(fitted), .3 * error(baseline))
        result = fitted.project_smooth(observed, original)
        np.testing.assert_array_equal(fitted.forward(result), observed)

    def test_fit_can_reduce_the_field_to_keep_an_unseen_endpoint_attainable(self):
        gains = (Fraction(1),) * 3
        base = ChannelAffineCamera(2, gains, (30, 30, 30))
        means = np.full((10, 12, 3), 100, np.uint8)
        image = means.repeat(2, axis=0).repeat(2, axis=1)
        x = (2 * np.arange(12) + 1) / 12 - 1
        field = np.rint(-18 * x * 8).astype(np.int16)
        field = np.broadcast_to(field[None, :, None], means.shape)
        truth = SpatialResponseCamera(2, gains, (30, 30, 30), field)
        raw = truth.forward(image)
        raw[0, -1] = 30
        weights = np.ones(raw.shape[:2])
        weights[0, -1] = 0.
        low, high = truth.bounds(raw)
        self.assertTrue(np.any(low > high))

        fitted = fit_spatial_camera(raw, means, weights, base, shared=True)
        self.assertLess(int(np.abs(fitted.field).max()), int(np.abs(field).max()))
        corrected = fitted.project_smooth(raw, image)
        np.testing.assert_array_equal(fitted.forward(corrected), raw)
