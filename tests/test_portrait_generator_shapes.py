import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import portrait_generator_shapes as shapes
import portrait_style_feedback as feedback


class GeneratorShapeTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512, 512, 3), 125, np.uint8)
        self.raw = cv2.resize(self.pic, (32, 32))
        self.head = Mock(return_value=np.zeros((1, 4, 16, 32, 32), np.float32))

    def test_identity_has_no_half_pixel_shift(self):
        yy, xx = np.indices((128, 128), dtype=np.float32)
        base = np.stack([xx, yy], axis=-1)
        centers = tuple(shapes._centers(self.pic))
        identity = shapes.grid(centers, (0., 0., 0.))
        np.testing.assert_array_equal((identity[0]+1.)*64.-.5, base)
        for shape in shapes.SHAPES:
            grid = shapes.grid(iter(centers), shape)
            pts = (grid[0]+1.)*64.-.5
            np.testing.assert_array_equal(pts[:22], base[:22])
            self.assertGreater(np.max(abs(pts-base)), .5)
            dy, dx = np.gradient(pts, axis=(0, 1))
            self.assertGreater((dx[..., 0]*dy[..., 1]-dx[..., 1]*dy[..., 0]).min(), 0.)

    def test_replay_is_exact_and_constant_does_not_multiply(self):
        encode = Mock(return_value=())
        decode = Mock(return_value=self.pic)
        for x in [self.raw, self.raw[::2, ::2]]:
            pics, errors, keep = shapes.generate(x, self.head, encode, decode)
            self.assertEqual(errors, [0.]*5)
            self.assertEqual(keep, (0,))
            for v in pics:
                k = 512//len(x)
                sums = v.reshape(len(x), k, len(x), k, 3).sum((1, 3))
                np.testing.assert_array_equal((sums+k*k//2)//(k*k), x)
        self.assertEqual(encode.call_count, 2)
        self.assertEqual(decode.call_count, 10)

    def test_consensus_does_not_hide_mutually_different_alternatives(self):
        pair = {(0, 1): False, (0, 2): False, (1, 2): True}
        self.assertEqual(shapes._pack(range(3), pair, [1., 2., 3.]), (1, 2))
        pair[0, 1] = True
        self.assertEqual(shapes._pack(range(3), pair, [4., 2., 3.]), (0, 1))
        pair[0, 2] = True
        self.assertEqual(shapes._pack(range(3), pair, [1., 2., 3.]), (0, 1, 2))

    def test_bad_replay_cannot_gain_admission_through_landmarks(self):
        with patch('portrait_opening.measure') as measure:
            self.assertEqual(shapes.select([self.pic]*2, [1., 2.], Mock()), (0,))
            measure.assert_not_called()
        with self.assertRaises(ValueError):
            shapes.select([self.pic], [np.nan])

    def test_agreement_across_two_crop_scales(self):
        distance = {'left': .2, 'right': .2, 'mouth': .1}
        with patch('portrait_shared_appearance.distance', return_value=distance), \
                patch('portrait_opening.measure') as measure:
            a = np.full((2, 3), 8.)
            b = np.full((2, 3), 12.)
            measure.side_effect = [a, b]
            self.assertEqual(shapes.select([self.pic]*2, [1., 1.], Mock()), (0, 1))
            b[1, 0] = 8.
            measure.side_effect = [a, b]
            self.assertEqual(shapes.select([self.pic]*2, [1., 1.], Mock()), (0,))

    def test_retry_runs_the_same_generator_on_cpu(self):
        gpu = (Mock(side_effect=RuntimeError('device')), None, 'GPU')
        cpu = (Mock(return_value=()), Mock(return_value=self.pic), 'CPU')
        with patch.object(feedback, 'split_runner', side_effect=[gpu, cpu]) as load:
            result = feedback.runner('local', shapes=True)(self.raw, self.head)
            self.assertEqual(result[-1], 'CPU')
            self.assertEqual(len(result[0]), 5)
            for call in load.call_args_list:
                self.assertIs(call.kwargs['transform'], shapes.steer)


class FullCropTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512, 512, 3), 128, np.uint8)
        self.pics = [self.pic]*5

    def test_no_unverified_or_duplicate_suggestions(self):
        import portrait_screen_generator as screen

        fixed = [(0, self.pic, {})]
        with patch.object(screen.shared, 'supported', return_value=True), \
                patch.object(screen.shared, 'separated', return_value=False):
            out = screen.augment(self.pic, fixed, self.pics, [1.]*5, None)
            self.assertEqual(out, fixed)
        with patch.object(screen.shared, 'supported', return_value=False):
            self.assertEqual(screen.augment(self.pic, [], self.pics, [1.]*5, None), [])

    def test_revisit_every_replayable_proposal_on_final_pixels(self):
        import portrait_screen_generator as screen

        with patch.object(screen.shared, 'supported', return_value=True), \
                patch.object(screen.shared, 'separated', return_value=True):
            rows = screen.augment(self.pic, [(-1, self.pic, {})], self.pics,
                                  [2., 3., 2.1, 2.4, 6.], None)
            self.assertEqual([k for k, _, _ in rows], [-1, 3, 5, 6])

    def test_one_renderer_for_both_scales_and_device_fallback(self):
        import portrait_screen_generator as screen

        with patch.object(screen.feedback, 'split_runner', side_effect=[
                ('broken', None, ['GPU']), ('encoder', 'decoder', ['CPU'])]) as load, \
                patch.object(screen, 'analyze', side_effect=[RuntimeError(), {'rows': []}]):
            run = screen.runner('file', None)
            self.assertEqual(run(self.pic)['devices'], ['CPU'])
            self.assertEqual([call.args[1] for call in load.call_args_list], ['GPU', 'CPU'])

    def test_reject_invalid_candidates(self):
        import portrait_screen_generator as screen

        for errors in ([1.]*4, [np.nan]*5, [-1.]*5):
            with self.assertRaises(ValueError):
                screen.augment(self.pic, [], self.pics, errors, None)

    def test_separate_exploration_never_suppresses_the_default_center(self):
        import portrait_screen_generator as screen

        with patch.object(screen.shared, 'supported', return_value=True), \
                patch.object(screen.shared, 'separated', side_effect=[False, False, True]):
            rows, wide = screen.augment(self.pic, [], self.pics, [1., 1., 1., 5., 5.],
                                        None, both=True)
            self.assertEqual([i for i, _, _ in rows], [3])
            self.assertEqual([i for i, _, _ in wide], [4, 5])
