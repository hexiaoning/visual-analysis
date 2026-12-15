import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_regional_light as light
import portrait_source_profile as profile


class SourceProfileTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((512, 512), dtype=np.float32)
        self.edge = np.float32(125.+65.*np.tanh((x-255.5)/3.4))
        self.photo = np.repeat(self.edge[..., None], 3, axis=2).astype(np.uint8)

    def test_steepening_is_bounded_antisymmetric_and_orthogonal_to_edge(self):
        delta = profile.steepen(self.edge, 1.88)
        self.assertLessEqual(np.abs(delta).max(), 22.)
        self.assertLess(delta[190, 253], 0.)
        self.assertGreater(delta[190, 258], 0.)
        np.testing.assert_allclose(delta, -delta[:, ::-1], atol=2.e-3)
        np.testing.assert_allclose(delta[12], delta[389], atol=1.e-5)

    def test_constant_signal_is_unchanged_and_never_a_clear_result(self):
        flat = np.full_like(self.photo, 82)
        with np.errstate(all="raise"):
            self.assertFalse(np.any(profile.steepen(self.edge*0., 1.88)))
            self.assertIsNone(profile.select_source(flat, flat, False))

    def test_invalid_replacement_falls_back_only_to_eligible_source(self):
        with patch.object(profile, "revise", return_value=("weave", np.zeros_like(self.photo))), \
             patch.object(profile.shared, "measure", side_effect=lambda _, v: dict(ok=v is self.photo)), \
             patch.object(profile.shared, "supported", side_effect=lambda stats: stats['ok']):
            self.assertIsNone(profile.select_source(self.photo, self.photo, False))
            result, stats = profile.select_source(self.photo, self.photo, True)
            self.assertIs(result, self.photo)
            self.assertTrue(stats['ok'])

    def test_grid_is_not_promoted_for_its_texture(self):
        grid = np.zeros_like(self.photo)
        grid[::2] = 255
        self.assertEqual(profile.revise(grid, self.photo), ("grid", None))
        self.assertIsNone(profile.select_source(grid, self.photo, False))

    def test_source_is_kept_when_only_generated_duplicates_compete(self):
        record = dict(correlation=.95, min=.95)
        with patch.object(light.m, '_guidance', return_value=(self.photo, True)), \
             patch.object(light, 'select_source', return_value=(self.photo, record)), \
             patch.object(light.m, 'measure', return_value=dict(min=.999, correlation=.999)), \
             patch.object(light.m, 'supported', return_value=True), \
             patch.object(light.m, 'separated', return_value=False):
            rows = light.choose(self.photo, [self.photo]*3)
        self.assertEqual([index for index, _, _ in rows], [-1])

    def test_first_view_suppresses_isolated_glare_without_editing_source(self):
        plain = np.full_like(self.photo, 100)
        cv2.circle(plain, (180, 240), 10, (255, 255, 255), -1)
        original = plain.copy()
        low, regular, _ = light.conditions(plain)
        self.assertLess(int(low[240, 180, 1]), int(regular[240, 180, 1]))
        np.testing.assert_array_equal(plain, original)
