import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_reflected_ensemble as ensemble
import portrait_repeatable_motion as motion
import portrait_screen_generator as screen


class RepeatableMotionTests(unittest.TestCase):
    def setUp(self):
        noise = np.random.default_rng(7).integers(0, 256, (512, 512, 3), np.uint8)
        self.pic = cv2.GaussianBlur(noise, (0, 0), 1.8)

    def test_rotation_and_scaling_do_not_count(self):
        transform = cv2.getRotationMatrix2D((253, 280), 2., .97)
        peer = cv2.warpAffine(self.pic, transform, (512, 512))
        self.assertFalse(motion.signatures([self.pic, peer])(0, 1))

    def test_bidirectional_local_warp(self):
        y, x = np.indices((512, 512), dtype=np.float32)
        peer = cv2.remap(self.pic, x+3.5*np.sin(y/9.), y+3.*np.sin(x/11.), cv2.INTER_LINEAR)
        a, b = motion._texture(self.pic), motion._texture(peer)
        self.assertGreaterEqual(np.count_nonzero(motion.displacement(a, b) > 1.1), 2)
        self.assertTrue(motion.signatures([self.pic, peer])(0, 1))

    def test_tracking_requires_both_scales_and_enough_support(self):
        p, _ = motion._tracking_points()
        shift = np.random.default_rng(2).normal(size=p.shape)*4.
        ok = np.ones(len(p), bool)
        for other in ((-shift, ok), (shift, ~ok)):
            with patch.object(motion, '_motion', side_effect=[(shift, ok), other]):
                self.assertFalse(motion.displacement(None, None).any())

    def test_fine_texture_and_motion_in_same_regions(self):
        scores = dict(zip(motion.REGIONS, [.17, .11, .05, .03]))
        self.assertTrue(motion.stable([1.1, 1.1, 0., 0.], scores))
        self.assertFalse(motion.stable([1.9, .9, 2., 2.], scores))

    def test_never_drop_center_or_add_redundant_peers(self):
        def diff(a, b):
            return {a, b} not in ({0, 1}, {2, 3})
        with patch.object(motion, 'signatures', return_value=diff):
            self.assertEqual(motion.select([None]*6, [2., 1., 2., 1., 1., 4.]), (0, 3, 4))
        for errors in ([], [np.nan], [1., -1.], [1.]*7):
            with self.assertRaises(ValueError):
                motion.select([None]*len(errors), errors)

    def test_independent_mirror_returns_to_observed_orientation(self):
        raw = cv2.resize(self.pic, (32, 32), interpolation=cv2.INTER_AREA)
        raw[:, :16] -= 25
        full = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_NEAREST)
        reflected = cv2.flip(full, 1)
        reflected[0, 0, 0] += 10
        with patch.object(ensemble.shapes, '_prepare', side_effect=[((), full), ((), reflected)]) as prepare:
            pictures, errors = ensemble.render(raw, None, None, Mock(return_value=full))
        np.testing.assert_array_equal(prepare.call_args_list[1].args[0], raw[:, ::-1])
        self.assertEqual(errors, [0.]*6)
        np.testing.assert_array_equal(pictures[-1], reflected[:, ::-1])
        self.assertFalse(np.array_equal(pictures[0], pictures[-1]))

    def test_coverage_additions_respect_all_default_rows_and_replay(self):
        fixed = [(-1, self.pic, {})]
        def different(a, b):
            return {a, b} not in ({4, -1}, {5, 3})
        with patch.object(screen.shared, 'supported', return_value=True), \
                patch.object(screen.shared, 'separated', side_effect=lambda a, b: False), \
                patch.object(motion, 'signatures', return_value=different):
            rows, more = screen.augment(self.pic, fixed, [self.pic]*6, [1., 1., 1., 3., 4., 1.],
                                        None, coverage=True)
        self.assertEqual([k for k, _, _ in rows], [-1])
        self.assertEqual([k for k, _, _ in more], [3, 8])

    def test_coverage_survives_device_retry(self):
        with patch.object(screen.feedback, 'split_runner', side_effect=[
                ('encoder', 'decoder', ['GPU']), ('encoder', 'decoder', ['CPU'])]), \
                patch.object(screen, 'analyze', side_effect=[RuntimeError(), {'rows': []}]) as analyze:
            run = screen.runner('file', None, coverage=True)
            self.assertEqual(run(self.pic)['devices'], ['CPU'])
            self.assertTrue(all(call.kwargs['coverage'] for call in analyze.call_args_list))
