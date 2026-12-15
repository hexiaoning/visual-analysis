import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_regional_light as light


class FinalComparisonTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 128, np.uint8)
        self.prediction = np.zeros((1, 4, 16, 32, 32), np.float32)
        y, x = np.indices((512, 512))
        self.patterns = [cv2.cvtColor(np.where(t % 16 < 8, 80, 176).astype(np.uint8),
                                      cv2.COLOR_GRAY2BGR) for t in (x, y)]

    def test_revisit_preview_after_an_identical_low_resolution_signature(self):
        # Simulate one initially imperceptible difference amplified by restoration.
        frames = [np.full((128, 128, 3), 128, np.uint8) for _ in range(5)]
        frames[3][0:4, 0:4] = 129

        def restore(pic):
            return self.patterns[int(pic[0, 0, 0] > 128)]

        with patch.object(joint, 'candidates', return_value=frames):
            before = joint.high_resolution(self.raw, None, restore)
            after = joint.high_resolution(self.raw, None, restore, all_heads=True)
        self.assertEqual([k for k, _ in before], [0])
        self.assertEqual([k for k, _ in after], [0, 3])
        np.testing.assert_array_equal(before[0][1], after[0][1])
        for _, pic in after:
            sums = pic.reshape(32, 16, 32, 16, 3).sum((1, 3))
            np.testing.assert_array_equal((sums+128)//256, self.raw)

    def test_do_not_replace_kept_candidates_or_duplicate_extras(self):
        first, second = self.patterns
        selected = joint.extend_selection([(0, first), (5, second)], [(1, second), (4, first)])
        self.assertEqual([k for k, _ in selected], [0, 5])
        selected = joint.extend_selection([(0, first)], [(1, second), (4, second)])
        self.assertEqual([k for k, _ in selected], [0, 1])

    def test_enumerate_mutually_different_additions(self):
        # Adding 1 would prevent choosing both 2 and 3.
        with patch.object(joint, 'bands', side_effect=[0, 1, 2, 3]), \
             patch.object(joint, 'distinct', side_effect=lambda a, b: 0 in (a, b) or 1 not in (a, b)):
            pic = self.patterns[0]
            selected = joint.extend_selection([(0, pic)], [(i, pic) for i in range(1, 4)])
        self.assertEqual([k for k, _ in selected], [0, 2, 3])

    def test_reject_missing_anchor_or_repeated_indices(self):
        row = (0, self.patterns[0])
        for base, extra in (([], [row]), ([row], [row]), ([row], [row]*6)):
            with self.assertRaises(ValueError):
                joint.extend_selection(base, extra)

    def test_reflected_and_expanded_paths_are_composable(self):
        calls = []

        def restore(frame):
            calls.append(frame)
            return np.full_like(frame, 128)

        rows = joint.high_resolution(self.raw, lambda _: self.prediction, restore,
                                     reflected=True, all_heads=True)
        self.assertEqual(len(calls), 6)
        self.assertEqual([k for k, _ in rows], [0])

    def test_screen_entry_requests_all_heads_and_rechecks_support(self):
        raw = self.patterns[0]
        with patch.object(joint, 'high_resolution', return_value=[(3, raw)]) as draw, \
             patch.object(light.m, 'supported', return_value=False):
            result = list(light.extra_views(raw, raw, [], None, None, all_heads=True))
            self.assertTrue(draw.call_args.kwargs['all_heads'])
            self.assertEqual(result, [])