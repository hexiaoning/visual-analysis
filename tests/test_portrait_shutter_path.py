import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_shutter_path as path


class ShutterChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grid = np.random.default_rng(665).integers(0, 256, (512, 512, 3), np.uint8)
        cls.image = cv2.GaussianBlur(grid, (9, 9), 2.)

    def test_constant_has_no_motion_evidence(self):
        x = np.full_like(self.image, 99)
        self.assertEqual(path.select(x, [x]*4), [])

    def test_validate_each_frame(self):
        with self.assertRaises(ValueError):
            path.support(self.image, [self.image]*3)
        with self.assertRaises(ValueError):
            path.support(self.image, [self.image]*3+[self.image[1:]])

    def test_registered_shift_and_reversal(self):
        pics = [np.roll(self.image, dx, axis=1) for dx in (-3, -1, 1, 3)]
        joint, shifts = path.support(self.image, pics)
        self.assertTrue(path.follows(joint, shifts, 0))
        self.assertTrue(path.follows(joint, shifts[::-1], 3))
        self.assertFalse(path.follows(joint, [shifts[0], shifts[3], shifts[0], shifts[3]], 0))
        self.assertFalse(path.follows(joint, [shifts[3]]*4, 0))
        self.assertFalse(path.follows(dict.fromkeys(joint, .5), shifts, 0))

    def test_returns_original_for_no_change_network(self):
        def repeat(x):
            return np.repeat(x[None], 4, axis=0)
        views = path.proposals(self.image, repeat)
        self.assertEqual(len(views), 4)
        self.assertTrue(all(np.array_equal(views[0], x) for x in views))
        self.assertLessEqual(len(path.select(self.image, views)), 1)

    def test_endpoints_cannot_displace_supported_middle(self):
        good = dict(noise=.3, pre_detail=6., mean=.98, min=.92, mid=.90, correlation=.98)
        with patch.object(path.anchor, 'measurements', return_value=dict.fromkeys(range(4), good)), \
                patch.object(path, 'compare', return_value=({(0, 3)}, {})), \
                patch.object(path.screen, '_visible_subset', side_effect=lambda rows: rows):
            rows = path.select(self.image, [self.image]*4)
            self.assertEqual([i for i, _, _ in rows], [2])

    def test_hardware_fallback(self):
        with patch('portrait_exposure_states.runner', side_effect=[RuntimeError(), (None, ['CPU'])]), \
                patch.object(path, 'proposals', return_value=[self.image]*4):
            _, hardware = path.predict(self.image, 'model')
            self.assertEqual(hardware, ['CPU'])
        with patch('portrait_exposure_states.runner', side_effect=RuntimeError()):
            with self.assertRaises(RuntimeError):
                path.predict(self.image, 'model', cpu=True)

    def test_fallback_only_on_abstention(self):
        from unittest.mock import Mock
        decode = Mock(return_value=([1], ['CPU']))
        with patch.object(path, 'predict', return_value=([2], ['CPU'])):
            self.assertEqual(path.resolve(self.image, 'm', decode)[0], [2])
            decode.assert_not_called()
        with patch.object(path, 'predict', return_value=([], ['CPU'])):
            self.assertEqual(path.resolve(self.image, 'm')[0], [])
            self.assertEqual(path.resolve(self.image, 'm', decode)[0], [1])
            decode.assert_called_once_with(self.image)

    def test_screen_interference_cannot_pass_as_detail(self):
        stripe = np.tile(np.uint8([90, 110, 130, 110]), (512, 128))
        image = cv2.cvtColor(stripe, cv2.COLOR_GRAY2BGR)
        self.assertGreater(path.grid_energy(image), .02)
        self.assertEqual(path.select(image, [image]*4), [])
        self.assertLess(path.grid_energy(self.image), .02)
