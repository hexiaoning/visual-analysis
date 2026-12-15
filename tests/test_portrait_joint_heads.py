import unittest
from unittest.mock import patch

import portrait_regional_light as light

import cv2
import numpy as np

import portrait_joint_heads as joint


class PortraitHeadsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(41)
        self.raw = self.rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        self.guesses = self.rng.normal(size=(1, 4, 16, 32, 32)).astype(np.float32)

    def check_replay(self, image, obs):
        k = len(image)//len(obs)
        sums = image.reshape(len(obs), k, len(obs), k, 3).sum((1, 3))
        np.testing.assert_array_equal((sums+k*k//2)//(k*k), obs)

    def test_independent_integer_replay_and_single_call(self):
        for side in (16, 32):
            seen = []
            raw = self.raw[:side, :side].copy()

            def predict(x):
                seen.append(x.shape)
                return self.guesses

            pics = list(joint.candidates(raw, predict))
            self.assertEqual(seen, [(1, 1, 32, 32)])
            self.assertEqual(len(pics), 5)
            for pic in pics:
                self.check_replay(pic, raw)
            np.testing.assert_array_equal(raw, self.raw[:side, :side])

    def test_reject_malformed_inputs(self):
        for image in (None, self.raw[..., 0], self.raw[:16], self.raw.astype('f')):
            with self.assertRaises(ValueError):
                joint.condition(image)
        for output in (self.guesses[:, :1], self.guesses*np.nan):
            with self.assertRaises(ValueError):
                list(joint.candidates(self.raw, lambda _: output))

    def test_identity_head_and_colour_duplicates(self):
        xs = list(joint.candidates(self.raw, lambda _: self.guesses[:, :1].repeat(4, axis=1)))
        self.assertEqual(joint.select(xs), (0,))
        gradient = self.rng.integers(0, 100, (128, 128, 3), dtype=np.uint8)
        self.assertEqual(joint.select([gradient, gradient+30]), (0,))

    def test_must_differ_in_same_region_at_both_scales(self):
        a, b = self.rng.normal(size=(2, 16, 16)).astype('f')*30
        same = (a, a, a, a)
        eyes = (b, b, a, a)
        other = (a, a, b, b)
        self.assertFalse(joint.distinct((same, same), (eyes, other)))
        self.assertTrue(joint.distinct((same, same), (eyes, eyes)))

    def test_recheck_once_restored_and_clipped(self):
        result = joint.high_resolution(self.raw, lambda _: self.guesses,
                                       lambda x: np.full_like(x, 120))
        self.assertEqual(len(result), 1)
        self.check_replay(result[0][1], self.raw)
        self.assertEqual(result[0][1].shape, (512, 512, 3))

    def test_selection_is_mutually_distinct(self):
        a = cv2.resize(self.raw, (128, 128))
        b = 255-a
        self.assertEqual(joint.select([a, a, b, b]), (0, 2))
        for invalid in ([], [a]*6):
            with self.assertRaises(ValueError):
                joint.select(invalid)

    def test_proxy_results_checked_against_every_retained_view(self):
        pic = cv2.resize(self.raw, (512, 512))
        old = [(0, pic, {})]
        with patch.object(joint, 'high_resolution', return_value=[(0, pic), (1, pic)]) as restore, \
             patch.object(light, 'register', return_value=pic), \
             patch.object(light, 'present', return_value=pic), \
             patch.object(light.m, 'supported', return_value=True):
            self.assertEqual(list(light.extra_views(pic, pic, old, None, None)), [])
            rows = list(light.extra_views(pic, pic, [], None, None))
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0][2]['joint'])
            self.assertEqual(restore.call_args.args[0].shape, (32, 32, 3))
            with patch.object(light.m, 'supported', return_value=False):
                self.assertEqual(list(light.extra_views(pic, pic, [], None, None)), [])