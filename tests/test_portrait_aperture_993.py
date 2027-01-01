import unittest

import cv2
import numpy as np

from portrait_aperture_993 import (FEATURES, MODES, coordinates, filter_replay,
                                   generate, seams, tone_replay)


class TestAperture(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512, 512, 3), 170, np.uint8)
        for u, v, w, h in FEATURES:
            cv2.ellipse(self.x, (u, v+3), (w//2, h//3), 0, 0, 360, (32, 32, 32), -1)

    def test_offset_and_nonfolding(self):
        paths = seams(self.x)
        for path, (_, y, w, _) in zip(paths, FEATURES):
            self.assertGreater(path[w], y)
        for mode in MODES:
            field = coordinates(paths, *mode)
            self.assertTrue(np.all(np.diff(field[..., 1], axis=0) > .35))
            np.testing.assert_array_equal(field[0, :, 0], np.arange(512))
            np.testing.assert_array_equal(field[:140, :, 1], np.indices((140, 512))[0])

    def test_mode_independence(self):
        pics = generate(self.x, self.x, lambda p: p)
        self.assertEqual(pics.shape, (6, 512, 512, 3))
        areas = [[np.sum(p[210:270, :, 0] < 100), np.sum(p[335:400, :, 0] < 100)]
                 for p in pics[2:]]
        self.assertLess(areas[0][0], areas[2][0])
        self.assertLess(areas[0][1], areas[1][1])
        self.assertEqual(areas[0][0], areas[1][0])
        self.assertEqual(areas[0][1], areas[2][1])

    def test_detection_veto(self):
        bank = np.stack([self.x]*6)
        _, replay, m = filter_replay(bank, lambda _: 0.)
        self.assertEqual(m['ids'], [1])
        self.assertEqual(len(replay), 4)
        self.assertTrue(np.isfinite(m['errors']).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            seams(self.x[:500])
        with self.assertRaises(ValueError):
            coordinates(seams(self.x), 0, 1)
        paths = seams(self.x)
        paths[0][2] = np.nan
        with self.assertRaises(ValueError):
            coordinates(paths, 1, -1)

    def test_exposure(self):
        shifted = cv2.GaussianBlur(self.x, (0, 0), 3.)+20
        replay, err, gain, bias = tone_replay(self.x, shifted, 3.)
        self.assertLess(err, 1.)
        self.assertEqual(replay.shape, shifted.shape)
        self.assertTrue(np.allclose(bias, 20, atol=1))
        self.assertTrue(np.allclose(gain, 1, atol=.02))
        with self.assertRaises(ValueError):
            tone_replay(self.x, shifted, 0.)