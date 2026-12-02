from fractions import Fraction
import unittest

import numpy as np

from portrait_affine_camera import ChannelAffineCamera, fit_photometric_cameras
from portrait_preimage import BlockMeanCamera
from portrait_response_camera import ChannelResponseCamera, INPUT_KNOTS, fit_response_camera


class PortraitResponseCameraTests(unittest.TestCase):
    def test_all_sums_match_fraction_replay_with_half_up_rounding(self):
        curves = ((-20, Fraction(91, 2), 135, 218, 300),
                  (5, 75, Fraction(301, 2), 198, 260),
                  (0, 52, 119, Fraction(359, 2), 238))
        sums = np.broadcast_to(np.arange(1021)[:, None, None], (1021, 3, 1))
        pixels = np.clip(sums - 255 * np.arange(4), 0, 255).reshape(-1, 4).astype(np.uint8)
        base = BlockMeanCamera(2)
        source = base.image(pixels, (1, 1021, 3))
        camera = ChannelResponseCamera(2, curves)
        replay = camera.forward(source)
        expected = []
        for amount in range(1021):
            mean = Fraction(amount, 4)
            seg = min(amount // 256, 3)
            left, right = INPUT_KNOTS[seg:seg + 2]
            fraction = (mean - left) / (right - left)
            expected.append([min(255, max(0, int((v[seg] + fraction * (v[seg + 1] - v[seg]) + Fraction(1, 2)) // 1)))
                             for v in curves])
        np.testing.assert_array_equal(replay[0], expected)
        lower, upper = camera.bounds(replay)
        self.assertTrue(np.all(np.arange(1021)[:, None] >= lower[0]))
        self.assertTrue(np.all(np.arange(1021)[:, None] <= upper[0]))

    def test_affine_equivalence_and_protected_projection(self):
        rng = np.random.default_rng(189)
        image = rng.integers(18, 238, (18, 12, 3), dtype=np.uint8)
        gains = (Fraction(5, 4), Fraction(6, 5), Fraction(7, 8))
        offsets = (-18, 10, 0)
        curves = [tuple(gain * x + offset for x in INPUT_KNOTS) for gain, offset in zip(gains, offsets, strict=True)]
        camera = ChannelResponseCamera(3, curves)
        raw = camera.forward(image)
        np.testing.assert_array_equal(raw, ChannelAffineCamera(3, gains, offsets).forward(image))
        proposal = image.copy()
        proposal[:, 1::3] //= 2
        mask = np.zeros(image.shape[:2], bool)
        mask[:, ::3] = True
        result = camera.project_smooth(raw, proposal, preserve=mask)
        np.testing.assert_array_equal(result[mask], proposal[mask])
        np.testing.assert_array_equal(camera.forward(result), raw)

        inverse = ChannelResponseCamera(3, [tuple((x - offset) / gain for x in INPUT_KNOTS)
                                             for gain, offset in zip(gains, offsets, strict=True)], inverse=True)
        np.testing.assert_array_equal(inverse.forward(image), raw)
        np.testing.assert_array_equal(inverse.bounds(raw), camera.bounds(raw))

    def test_nonlinear_fit_generalizes_to_interleaved_levels(self):
        shades = np.arange(16, 241, dtype=np.uint8).reshape(15, 15)
        colors = np.stack([shades, shades[::-1], shades[:, ::-1]], axis=-1)
        original = colors.repeat(3, axis=0).repeat(3, axis=1)
        known = ChannelResponseCamera(3, ((0, 105, 165, 208, 255), (0, 40, 101, 170, 257), (0, 71, 151, 201, 255)))
        raw = known.forward(original)
        holdout = (np.indices(shades.shape).sum(axis=0) % 2) == 0
        _, affine = fit_photometric_cameras(raw, colors, ~holdout, scale=3, initial_gain=Fraction(1))

        def errors(camera):
            return np.abs(camera.forward(original).astype(np.int16) - raw)[holdout].mean()

        for inverse in (False, True):
            fitted = fit_response_camera(raw, colors, ~holdout, scale=3, initial_gain=Fraction(1), shared=False,
                                         penalty=.003, inverse=inverse)
            self.assertLess(errors(fitted), errors(affine) * .4)
            restored = fitted.project_smooth(raw, original)
            np.testing.assert_array_equal(fitted.forward(restored), raw)
        with self.assertRaises(ValueError):
            ChannelResponseCamera(3, ((0, 0, 1, 2, 3),) * 3)
