import unittest

import numpy as np

from portrait_neutral_preimage import neutral_block_sums, project_neutral_first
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
