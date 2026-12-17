import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_motion_candidates as entry
import portrait_view_inversion as views


def head(x):
    return np.zeros((1, 4, 16, 32, 32), np.float32)


class ViewInversionTests(unittest.TestCase):
    def test_flat_color_and_zero_residual(self):
        raw = np.full((16, 16, 3), 120, np.uint8)
        preview = np.full((512, 512, 3), 90, np.uint8)
        np.testing.assert_array_equal(views._guide(raw, raw, preview), preview)
        moved = views._guide(raw, raw-6, preview)
        np.testing.assert_array_equal(moved, preview+6)

    def test_motion_direction_and_protected_border(self):
        row = np.linspace(20, 230, 32, dtype=np.uint8)
        raw = np.repeat(np.tile(row, (32, 1))[..., None], 3, axis=-1)
        center = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_LINEAR)
        moved = views._guide(raw, raw+3, center)
        self.assertLess(moved[:, 128:384].mean(), center[:, 128:384].mean())
        for spec in views.VIEWS:
            pic = views._restore(center, center, lambda x: x, spec)
            self.assertLess(np.abs(np.int16(pic)-center).max(), 3)
            self.assertTrue(np.array_equal(pic[:70], center[:70]))

    def test_exact_replay_and_corrected_bias(self):
        for side in (16, 32):
            raw = np.full((side, side, 3), 80, np.uint8)
            center = np.full((512, 512, 3), 80, np.uint8)
            camera = views.joint.BlockMeanCamera(512//side)
            variants = list(views.render(raw, center, head, lambda pic: pic+10))
            self.assertEqual(len(variants), 8)
            for pic, error in variants:
                self.assertTrue(camera.contains(raw, pic))
                self.assertTrue(np.isfinite(error))
            for a, b in zip(variants[::2], variants[1::2]):
                self.assertLess(b[1], a[1])
            with self.assertRaises(ValueError):
                next(views.render(raw, center+1, head, lambda x: x))
            with self.assertRaises(ValueError):
                next(views.render(raw, center, head, lambda x: x[:128]))

    def test_no_training_bank_and_fallback(self):
        raw = np.full((32, 32, 3), 112, np.uint8)
        center = np.full((512, 512, 3), 112, np.uint8)

        def runner(model, device, **kwargs):
            if device == 'GPU':
                raise RuntimeError('no device')
            return lambda pic: (pic,), lambda args: args[0], ['CPU']

        with (patch.object(entry.style, 'split_runner', side_effect=runner),
              patch.object(entry.generator, '_prepare', return_value=(None, center))):
            rows, devices = entry.predict(raw, head, None, None, mode='views')
        self.assertEqual(devices, ['CPU'])
        self.assertEqual([i for i, pic, loss in rows], [0])

    def test_screen_checks_against_all_previous_outputs(self):
        import portrait_screen_generator as screen
        import portrait_screen_subpixel as screen_filter
        raw = np.full((512, 512, 3), 123, np.uint8)
        with self.assertRaises(ValueError):
            screen.analyze(raw, head, None, None, view_inversion=True)
        fixed = [(0, raw, {})]
        peers = [(5, raw, {})]
        accepted = [(1200, raw, {})]

        def check(image, existing, infer, faces, first):
            self.assertIs(image, raw)
            self.assertEqual([i for i, _, _ in existing], [0, 5])
            self.assertEqual(first, 1200)
            self.assertEqual(len(list(faces)), 1)
            return accepted

        with (patch.object(screen.light, 'predictions', return_value=[]),
              patch.object(screen.light, 'choose', return_value=fixed),
              patch.object(screen.feedback, 'screen_input', return_value=raw[:32, :32]),
              patch.object(screen.ensemble, 'render', return_value=([raw], [1.])),
              patch.object(screen, 'augment', return_value=(fixed, peers)),
              patch.object(views, 'render', return_value=[(raw, 1.), (raw, 2.)]),
              patch.object(screen_filter, 'screen_candidates', side_effect=check),
              patch.object(screen.light, 'format_rows',
                           side_effect=lambda x, rows, n: dict(rows=[i for i, _, _ in rows]))):
            study = screen.analyze(raw, head, None, None, object(), view_inversion=True)
        self.assertEqual(study['alternatives'], [5, 1200])
