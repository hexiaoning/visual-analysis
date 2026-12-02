import unittest
from fractions import Fraction

import numpy as np

from portrait_opponent_preimage import smooth_opponent_preimage
from portrait_preimage import BlockMeanCamera


class PortraitOpponentReplayTests(unittest.TestCase):
    def test_preserves_integer_brightness_and_block_sums_under_saturation(self):
        rng = np.random.default_rng(165)
        guide = rng.integers(0, 256, (18, 24, 3), dtype=np.uint8)
        anchor = rng.integers(0, 256, guide.shape, dtype=np.uint8)
        anchor[3:7, :5] = (255, 0, 241)
        camera = BlockMeanCamera(3, Fraction(3, 2), -11)
        raw = camera.forward(anchor)

        cleaned = smooth_opponent_preimage(camera, raw, guide, anchor, sigma=1.8, passes=2)

        self.assertFalse(np.array_equal(cleaned, anchor))
        np.testing.assert_array_equal(camera.forward(cleaned), raw)
        np.testing.assert_array_equal(camera.blocks(cleaned).sum(axis=1), camera.blocks(anchor).sum(axis=1))
        np.testing.assert_array_equal(cleaned.astype(np.int16) @ [1, 2, 1], anchor.astype(np.int16) @ [1, 2, 1])

    def test_smooths_a_chromatic_repair_without_erasing_guide_texture(self):
        guide = np.full((32, 32, 3), 115, np.uint8)
        guide[:, ::4, 1] -= 21
        guide[::3, :, 0] -= 10
        anchor = guide.copy()
        anchor[:, 8:16, 0] += 23
        anchor[:, 8:16, 2] -= 23
        anchor[:, 16:24, 0] -= 21
        anchor[:, 16:24, 2] += 21
        camera = BlockMeanCamera(8)
        raw = camera.forward(anchor)

        cleaned = smooth_opponent_preimage(camera, raw, guide, anchor, sigma=3., passes=2)

        def correction_edge(image):
            correction = (image.astype(np.int16) - guide) @ [1, 0, -1]
            return np.square(np.diff(correction.astype(float), axis=1)).mean()

        self.assertLess(correction_edge(cleaned), correction_edge(anchor))
        np.testing.assert_array_equal(cleaned[..., 1], guide[..., 1])
        np.testing.assert_array_equal(camera.forward(cleaned), raw)

    def test_controls_and_invalid_inputs(self):
        anchor = np.full((4, 8, 3), 66, np.uint8)
        camera = BlockMeanCamera(4)
        raw = camera.forward(anchor)
        np.testing.assert_array_equal(smooth_opponent_preimage(camera, raw, anchor, anchor, sigma=2.), anchor)
        with self.assertRaises(ValueError):
            smooth_opponent_preimage(camera, raw, anchor, anchor, sigma=0.)
        with self.assertRaises(ValueError):
            smooth_opponent_preimage(camera, raw + 1, anchor, anchor, sigma=2.)
