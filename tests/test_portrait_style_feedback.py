import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_style_feedback as feedback
import portrait_shared_appearance as shared


class StyleFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((32, 32, 3), 128, np.uint8)
        self.img = np.full((512, 512, 3), 128, np.uint8)
        self.head = Mock(return_value=np.zeros((1, 4, 16, 32, 32), np.float32))

    def test_correct_only_style_and_coarse_spatial_features(self):
        base = tuple(np.full((1,), 10.) for _ in range(15))
        repeated = tuple(np.full((1,), 7.) for _ in range(9))
        sharp = tuple(np.full((1,), 9.) for _ in range(9))
        result = feedback._correct(base, repeated, sharp, 1., .6)
        np.testing.assert_allclose(np.concatenate(result[:9]), 14.2)
        for x, y in zip(result[9:], base[9:]):
            self.assertIs(x, y)
        np.testing.assert_array_equal(np.concatenate(base), np.full(15, 10.))

    def test_replay_before_projection_and_do_not_present_duplicates(self):
        codes = [tuple(np.array([v], dtype=np.float32) for _ in range(15))
                 for v in [10., 7., 9.]]
        encode = Mock(side_effect=codes)
        decode = Mock(side_effect=[self.img+10, self.img+3, self.img-20])
        pics, errors, kept = feedback.generate(self.raw, self.head, encode, decode)
        self.assertEqual(errors, [10., 3., 20.])
        self.assertEqual(kept, (1,))
        self.assertEqual(encode.call_count, 3)
        np.testing.assert_array_equal(encode.call_args_list[1].args[0], self.img+10)
        for pic in pics:
            total = pic.reshape(32, 16, 32, 16, 3).sum((1, 3))
            np.testing.assert_array_equal((total+128)//256, self.raw)

    def test_fixed_point_skips_empty_feedback(self):
        decode = Mock(return_value=self.img)
        for x in (self.raw, self.raw[::2, ::2]):
            _, errors, kept = feedback.generate(x, self.head, Mock(), decode)
            self.assertEqual((errors, kept), ([0.], (0,)))
        self.assertEqual(decode.call_count, 2)

    def test_keep_meaningful_distinct_variant(self):
        y, x = np.indices((512, 512))
        frames = [cv2.cvtColor(np.where(axis % 16 < 8, 80, 176).astype(np.uint8),
                               cv2.COLOR_GRAY2BGR) for axis in (x, y)]
        with patch.object(feedback, '_render', return_value=[frames[0], *frames]):
            _, _, kept = feedback.generate(self.raw, self.head, None, None)
            self.assertEqual(kept, (0, 2))

    def test_failover_replays_whole_call_once_then_stays_on_cpu(self):
        gpu = (Mock(side_effect=RuntimeError("device error")), None, 'GPU')
        cpu = (Mock(), Mock(return_value=self.img), 'CPU')
        with patch.object(feedback, 'split_runner', side_effect=[gpu, cpu]) as load:
            run = feedback.runner('file')
            for _ in range(2):
                self.assertEqual(run(self.raw, self.head)[-1], 'CPU')
            self.assertEqual([call.args[-1] for call in load.call_args_list], ['GPU', 'CPU'])
        with patch.object(feedback, 'split_runner', side_effect=RuntimeError("missing")) as load:
            with self.assertRaises(RuntimeError):
                feedback.runner('file', cpu=True)(self.raw, self.head)
            self.assertEqual(load.call_count, 1)

    def test_actual_crop_must_support_the_new_feature(self):
        with patch.object(shared, 'supported', return_value=False):
            self.assertFalse(list(feedback.screen(self.img, [], [(0, self.img)])))
        with patch.object(shared, 'supported', return_value=True), \
                patch.object(shared, 'separated', return_value=False):
            self.assertFalse(list(feedback.screen(self.img, [self.img], [(1, self.img)])))

    def test_feedback_rejects_high_error_before_deduplication(self):
        pics = [self.img]*3
        with patch('portrait_joint_heads.distinct', return_value=True):
            self.assertEqual(feedback.select(pics, [2.1, 2., 2.9]), (1, 0))
            self.assertEqual(feedback.select(pics, [2., 2.1, 2.8]), (0, 1, 2))
        for errors in ([1., 2.], [np.nan, 2., 3.], [-1., 2., 3.]):
            with self.assertRaises(ValueError):
                feedback.select(pics, errors)
