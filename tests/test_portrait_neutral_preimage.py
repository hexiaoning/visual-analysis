import unittest
from fractions import Fraction

import numpy as np

from portrait_neutral_preimage import mix_exact_preimages, neutral_block_sums, project_neutral_first
from portrait_preimage import BlockMeanCamera


class PortraitNeutralPreimageTests(unittest.TestCase):
    def test_neutral_shift_minimizes_integer_residue_under_saturation_limits(self):
        rng = np.random.default_rng(411)
        raw = rng.integers(0, 40, (12, 7, 3))
        lo = rng.integers(0, 50, raw.shape)
        hi = lo + rng.integers(0, 9, raw.shape)
        dark = -rng.integers(0, 14, raw.shape[:2])
        light = rng.integers(0, 14, raw.shape[:2])
        result = neutral_block_sums(raw, lo, hi, dark, light)
        for idx in np.ndindex(dark.shape):
            supported = np.arange(dark[idx], light[idx]+1)
            values = raw[idx] + supported[:, None]
            costs = np.sum((values-np.clip(values, lo[idx], hi[idx]))**2, axis=1)
            self.assertEqual(costs[result[idx]-dark[idx]], costs.min())

    def test_common_stage_preserves_bgr_differences_and_can_finish_exactly(self):
        source = np.array([[[0, 35, 60], [65, 144, 217]], [[32, 70, 81], [160, 210, 245]]], np.uint8)
        camera = BlockMeanCamera(2)
        observation = camera.forward(source + 4)
        output, neutral = project_neutral_first(camera, observation, source)
        np.testing.assert_array_equal(output, neutral)
        self.assertTrue(camera.contains(observation, output))
        delta = neutral.astype(np.int16) - source
        np.testing.assert_array_equal(delta, np.repeat(delta[..., :1], 3, axis=2))

    def test_conflicting_extreme_channels_get_exact_remaining_repair(self):
        source = np.full((4, 4, 3), 70, np.uint8)
        source[:, :, 0] = np.arange(16).reshape(4, 4)*10
        camera = BlockMeanCamera(2)
        observation = np.array([[[255, 0, 46], [22, 210, 183]], [[30, 53, 255], [200, 0, 0]]], np.uint8)
        output, neutral = project_neutral_first(camera, observation, source)
        self.assertTrue(camera.contains(observation, output))
        delta = neutral.astype(np.int16) - source
        np.testing.assert_array_equal(delta, np.repeat(delta[..., :1], 3, axis=2))

    def test_mix_balances_fractional_pixels_with_different_valid_block_sums(self):
        first = np.full((2, 2, 3), 10, np.uint8)
        first[0] = 9
        second = np.full_like(first, 10)
        second[0, 0] = 11
        camera = BlockMeanCamera(2)
        observation = camera.forward(first)
        self.assertTrue(camera.contains(observation, second))
        result = mix_exact_preimages(camera, observation, first, second, Fraction(1, 3))
        self.assertTrue(camera.contains(observation, result))
        np.testing.assert_array_equal(camera.blocks(result).sum(axis=1), 39)
        predicted = (2*first.astype(float)+second)/3
        self.assertLess(np.max(np.abs(result-predicted)), 1.)

    def test_mix_rejects_different_observations(self):
        a = np.full((2, 2, 3), 10, np.uint8)
        camera = BlockMeanCamera(2)
        with self.assertRaises(ValueError):
            mix_exact_preimages(camera, camera.forward(a), a, a+100, Fraction(1, 2))

    def test_mix_widens_both_byte_arrays_before_multiplying(self):
        src = np.array([[[242, 210, 180], [248, 215, 192]],
                        [[244, 212, 180], [244, 211, 181]]], np.uint8)
        camera = BlockMeanCamera(2)
        observation = camera.forward(src)
        result = mix_exact_preimages(camera, observation, src, src, Fraction(2, 3))
        np.testing.assert_array_equal(result, src)
