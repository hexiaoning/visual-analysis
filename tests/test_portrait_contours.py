import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_regional_light as light


class ContourTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 128, np.uint8)
        self.prediction = np.zeros((1, 4, 16, 32, 32), np.float32)

    def test_validate_before_generating(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        with self.assertRaises(ValueError):
            list(joint.guided_views(self.raw, pic, None))
        pic.fill(128)
        self.prediction[0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(joint.guided_views(self.raw, pic, lambda _: self.prediction))

    def test_constant_does_not_multiply_or_repeat_the_renderer(self):
        draw = Mock(side_effect=lambda frame: np.full_like(frame, 128))
        rows = joint.high_resolution(self.raw, lambda _: self.prediction, draw,
                                     edges=lambda _: self.prediction)
        self.assertEqual(draw.call_count, 1)
        self.assertEqual([i for i, _ in rows], [0])

    def test_displaced_details_replay_both_input_sizes(self):
        rng = np.random.default_rng(628)
        primary = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        pred = rng.standard_normal(self.prediction.shape).astype(np.float32)
        for side in (16, 32):
            k = 512//side

            def replay(img):
                sums = img.reshape(side, k, side, k, 3).sum((1, 3))
                return ((sums+k*k//2)//(k*k)).astype(np.uint8)

            raw = replay(primary)
            rows = list(joint.guided_views(raw, primary, lambda _: pred))
            self.assertEqual(len(rows), 5)
            for pic in rows:
                np.testing.assert_array_equal(replay(pic), raw)
            self.assertFalse(np.array_equal(rows[1], rows[2]))

    def test_existing_views_survive_contour_expansion(self):
        pic = np.full((512, 512, 3), 128, np.uint8)
        old = [(i, pic) for i in range(6)]
        with patch.object(joint, 'guided_views', return_value=[pic]*5):
            rows = joint.guided_selection(self.raw, old, None)
        self.assertEqual([i for i, _ in rows], list(range(6)))

    def test_screen_rejection_still_applies(self):
        image = cv2.resize(self.raw, (512, 512))
        with patch.object(joint, 'high_resolution', return_value=[(7, image)]) as render, \
                patch.object(light.m, 'supported', return_value=False):
            self.assertEqual(list(light.extra_views(image, image, [], None, None, edges=render)), [])
            self.assertIs(render.call_args.kwargs['edges'], render)