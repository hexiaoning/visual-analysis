import unittest
from unittest.mock import patch

import cv2
import numpy as np

import portrait_regional_light as light


class RegionalLightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.photo = np.full((512, 512, 3), 137, np.uint8)
        for x in (190, 320):
            cv2.ellipse(cls.photo, (x, 240), (26, 9), 0, 0, 360, (40, 40, 40), -1)
        cv2.line(cls.photo, (220, 380), (295, 378), (45, 60, 90), 5)

    def test_three_bounded_views_for_clipped_or_dark_input(self):
        for level in (0, 255):
            x = np.full_like(self.photo, level)
            with np.errstate(all="raise"):
                views = list(light.predictions(x, lambda v: v))
            self.assertEqual(len(views), 3)
            for view in views:
                self.assertEqual(view.shape, x.shape)
                self.assertEqual(view.dtype, np.uint8)
            self.assertTrue(np.all(x == level))

    def test_mirror_and_crop_are_undone(self):
        original = self.photo.copy()
        direct, mirror, scaled = light.predictions(original, lambda v: v)
        inputs = list(light.conditions(original))
        np.testing.assert_array_equal(direct, inputs[0])
        np.testing.assert_array_equal(mirror, inputs[1])
        self.assertLess(cv2.absdiff(scaled, inputs[2])[30:-30, 30:-30].mean(), 1.)
        np.testing.assert_array_equal(original, self.photo)

    def test_prediction_cannot_redraw_the_background(self):
        flipped = 255-self.photo
        a = light.present(self.photo, self.photo)
        b = light.present(self.photo, flipped)
        np.testing.assert_array_equal(a[:140], b[:140])
        np.testing.assert_array_equal(a[:, :65], b[:, :65])
        self.assertTrue(np.any(a[230:250] != b[230:250]))

    def test_duplicate_predictions_produce_one_row(self):
        with patch.object(light.m, '_guidance', return_value=(self.photo, True)):
            rows = light.compose(self.photo, [self.photo]*3)
        self.assertEqual(rows['tested'], 3)
        self.assertEqual(len(rows['rows']), 1)
        self.assertIn('replay', rows['rows'][0])

    def test_flat_input_cannot_support_a_portrait(self):
        flat = np.zeros_like(self.photo)
        self.assertEqual(light.choose(flat, [self.photo]), [])
        for views in ([], [self.photo]*4):
            with self.assertRaises(ValueError):
                light.choose(flat, views)

    def test_detector_recheck_precedes_inference(self):
        with patch.object(light.m, 'align_screen', return_value=(self.photo, {})), \
             patch.object(light.m, 'face_confirmed', return_value=False):
            item = light.study(self.photo, None, lambda _: self.fail("unexpected inference"))
        self.assertTrue(item['unconfirmed'])
        self.assertEqual(item['rows'], [])
