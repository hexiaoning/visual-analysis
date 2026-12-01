import unittest

import numpy as np

from portrait_curved_preimage import _interval_rows, project_curved_preimage
from portrait_preimage import BlockMeanCamera


class PortraitCurvedPreimageTests(unittest.TestCase):
    def test_interval_projection_shifts_unclipped_values_only_when_needed(self):
        source = np.array([[10, 20, 80], [-20, 150, 300], [10, 10, 10]], np.float32)
        actual = _interval_rows(source, np.array([90, 300, 42]), np.array([120, 355, 60]))
        np.testing.assert_allclose(actual, [[10, 20, 80], [0, 102.5, 252.5], [14, 14, 14]], atol=.0001)

    def test_replay_and_fixed_sum_route_respect_distinct_constraints(self):
        rng = np.random.default_rng(131)
        draft = rng.integers(50, 230, (8, 10, 3), dtype=np.uint8)
        camera = BlockMeanCamera(2)
        obs = camera.forward(np.roll(draft, 1, axis=1))
        anchor = camera.project_smooth(obs, draft)
        focus = np.ones(draft.shape[:2], np.float32)
        fixed = project_curved_preimage(camera, obs, draft, anchor, focus, iterations=8, fixed_sums=True)
        free = project_curved_preimage(camera, obs, draft, anchor, focus, iterations=8, anchor_radius=1.8)
        self.assertTrue(camera.contains(obs, fixed))
        self.assertTrue(camera.contains(obs, free))
        np.testing.assert_array_equal(camera.blocks(fixed).sum(axis=1), camera.blocks(anchor).sum(axis=1))

    def test_exact_draft_stays_exact_inside_its_quantization_bin(self):
        camera = BlockMeanCamera(2)
        draft = np.full((4, 4, 3), 67, np.uint8)
        anchor = draft.copy()
        anchor[0, 0] += 1
        raw = camera.forward(draft)
        actual = project_curved_preimage(camera, raw, draft, anchor, np.zeros(draft.shape[:2]))
        np.testing.assert_array_equal(actual, draft)
