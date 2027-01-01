import unittest
from unittest.mock import patch

import numpy as np

from portrait_camera_979 import display_balance, project, proposals, select


class CameraTest(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 128, np.uint8)
        self.faces = np.stack([self.x]*4)

    def test_brightness(self):
        dark = np.full_like(self.x, (25, 30, 105))
        out = display_balance(dark)
        self.assertGreater(out.mean(), dark.mean())
        self.assertLess(np.ptp(out), np.ptp(dark))
        np.testing.assert_array_equal(display_balance(self.x), self.x)

    def test_decoder_registration(self):
        self.x[:, :180] = 50
        clean, pics = proposals(self.x, [lambda q: q, lambda q: q])
        self.assertTrue(all(p[255, 30, 1] < p[255, 450, 1] for p in pics))
        self.assertEqual(clean.shape, self.x.shape)

    def test_constant_correction(self):
        sigma, pics, replay = project(self.x, self.faces+20)
        self.assertEqual(sigma, 1.)
        np.testing.assert_array_equal(pics, self.faces)
        np.testing.assert_array_equal(pics, replay)

    @patch('portrait_camera_979.measured_features', return_value=np.ones((5, 1)))
    @patch('portrait_camera_979.distinct_views', return_value=lambda i, j: False)
    def test_reject_missing_face_before_ranking(self, *_):
        replay = self.faces.copy()
        replay[1:] += 8
        chosen = select(self.x, self.faces, replay, [0, .5, .6, .8])
        self.assertEqual(chosen['ids'], [2])
        self.assertEqual(select(self.x, self.faces, replay, [0]*4)['ids'], [])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            proposals(self.x, [])
        with self.assertRaises(ValueError):
            project(self.x, self.faces[:2])
        with self.assertRaises(ValueError):
            select(self.x, self.faces, self.faces, [np.nan]*4)

    def test_offline_runner_omits_rejected_views(self):
        from pathlib import Path
        from portrait_camera_979 import offline_runner

        for ids in ([], [4, 1]):
            with patch('restore_portrait_set.restoration_runner') as make, \
                 patch('portrait_camera_979.candidates',
                       return_value=(self.faces, self.faces, dict(ids=ids))):
                run = offline_runner(Path('models'))
                pics, replay, metrics = run(self.x)
                self.assertEqual(make.call_count, 2)
                self.assertTrue(all(c.args[1] for c in make.call_args_list))
                self.assertEqual(pics.shape, (len(ids), 512, 512, 3))
                self.assertEqual(replay.shape, pics.shape)
                self.assertEqual(metrics['ids'], ids)

    def test_limit_contrast(self):
        from portrait_camera_979 import limit_detail

        self.faces[:, ::2] = 255
        self.faces[:, 1::2] = 0
        limited = limit_detail(self.x, self.faces)
        self.assertLess(np.ptp(limited), 8)
        np.testing.assert_array_equal(limit_detail(self.x, np.stack([self.x]*4)),
                                      np.stack([self.x]*4))