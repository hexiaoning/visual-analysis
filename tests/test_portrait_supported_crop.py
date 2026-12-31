import unittest

import cv2
import numpy as np

from portrait_supported_crop import supported_crop


class SupportedCrop(unittest.TestCase):
    def test_measured_pixels_unchanged_after_rotation(self):
        x = np.random.default_rng(123).integers(0, 256, (428, 443, 3), dtype=np.uint8)
        m = cv2.getRotationMatrix2D((210, 210), 17., 1.17)
        crop, support = supported_crop(x, m)
        prior = cv2.warpAffine(x, m, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        self.assertTrue(np.any(support == 0))
        self.assertTrue(np.any(support == 1))
        np.testing.assert_array_equal(crop[support == 1], prior[support == 1])

    def test_no_duplicate_above_source(self):
        x = np.zeros((512, 512, 3), np.uint8)
        x[70:80, 150:225] = 255
        m = np.array([[1., 0., 0.], [0., 1., 130.]])
        crop, support = supported_crop(x, m)
        self.assertEqual(np.max(support[:130]), 0)
        self.assertEqual(np.max(crop[:130]), 0)
        np.testing.assert_array_equal(crop[130:], x[:-130])

    def test_identity(self):
        x = np.random.default_rng(456).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        crop, support = supported_crop(x, np.eye(2, 3))
        np.testing.assert_array_equal(crop, x)
        self.assertTrue(np.all(support == 1))

    def test_bad_geometry(self):
        x = np.zeros((128, 128, 3), np.uint8)
        for m in (np.eye(3), np.zeros((2, 3)), np.full((2, 3), np.nan),
                  [[1, 0, 600], [0, 1, 0]]):
            with self.assertRaises(ValueError):
                supported_crop(x, m)
        with self.assertRaises(ValueError):
            supported_crop(x[:, :, 0], np.eye(2, 3))

    def test_detail_stays_within_local_colour_range(self):
        from portrait_supported_crop import directional_detail
        x = np.full((512, 512, 3), (12, 100, 170), np.uint8)
        x[:, 230:] = (190, 224, 170)
        x = cv2.GaussianBlur(x, (0, 0), 2.)
        y = directional_detail(x)
        kernel = np.ones((5, 5), np.uint8)
        self.assertTrue(np.all(y >= cv2.erode(x, kernel)))
        self.assertTrue(np.all(y <= cv2.dilate(x, kernel)))
        self.assertTrue(np.all(y[:, :, 2] == 170))
        self.assertTrue(np.any(x != y))
