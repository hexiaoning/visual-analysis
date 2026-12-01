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

    def test_protected_pixels_stay_exact_during_balanced_rounding(self):
        rng = np.random.default_rng(845)
        draft = np.full((6, 8, 3), 90, np.uint8)
        anchor = rng.integers(120, 240, draft.shape, dtype=np.uint8)
        camera = BlockMeanCamera(2)
        raw = camera.forward(anchor)
        mask = np.zeros(draft.shape[:2], bool)
        mask[:2, :2] = True
        mask[1:4, 2:5] = True
        focus = np.ones(draft.shape[:2], np.float32)
        for fixed in (False, True):
            with self.subTest(fixed_sums=fixed):
                actual = project_curved_preimage(camera, raw, draft, anchor, focus,
                                                 preserve=mask, fixed_sums=fixed)
                np.testing.assert_array_equal(actual[mask], anchor[mask])
                np.testing.assert_array_equal(camera.forward(actual), raw)
                self.assertTrue(np.any(actual[~mask] != anchor[~mask]))
                if fixed:
                    np.testing.assert_array_equal(camera.blocks(actual).sum(axis=1),
                                                  camera.blocks(anchor).sum(axis=1))

    def test_exact_draft_keeps_anchor_values_when_they_are_locked(self):
        camera = BlockMeanCamera(2)
        draft = np.full((4, 4, 3), 67, np.uint8)
        anchor = draft.copy()
        anchor[0, 0] = (71, 66, 71)
        anchor[0, 1] = (63, 68, 63)
        raw = camera.forward(draft)
        mask = np.zeros(draft.shape[:2], bool)
        mask[0, 0] = True
        focus = np.ones(draft.shape[:2], np.float32)
        actual = project_curved_preimage(camera, raw, draft, anchor, focus, preserve=mask)
        np.testing.assert_array_equal(camera.forward(actual), raw)
        np.testing.assert_array_equal(actual[mask], anchor[mask])
        fully_protected = project_curved_preimage(camera, raw, draft, anchor, focus,
                                                  preserve=np.ones_like(mask))
        np.testing.assert_array_equal(fully_protected, anchor)

    def test_empty_mask_agrees_with_unprotected_path(self):
        camera = BlockMeanCamera(2)
        draft = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        raw = camera.forward(np.flip(draft, axis=1))
        anchor = camera.project_smooth(raw, draft)
        focus = np.ones(draft.shape[:2], np.float32)
        plain = project_curved_preimage(camera, raw, draft, anchor, focus)
        actual = project_curved_preimage(camera, raw, draft, anchor, focus,
                                         preserve=np.zeros(draft.shape[:2], bool))
        np.testing.assert_array_equal(actual, plain)
