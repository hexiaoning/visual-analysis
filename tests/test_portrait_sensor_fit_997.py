import unittest

import cv2
import numpy as np

from portrait_sensor_fit_997 import (CLASSES, D, align_predictions, classify, fit,
                                     moments, predict, training_targets)


class SensorEstimator(unittest.TestCase):
    def test_motion_removed(self):
        rng = np.random.default_rng(997)
        y = rng.integers(0, 256, (128, 128), dtype='u1')
        refs = [np.roll(y, (i, -i), (0, 1)) for i in (-5, -2, 2, 5)]
        v = training_targets(np.stack([y, *refs]))
        np.testing.assert_allclose(v[24:-24, 24:-24], 0., atol=.001)

    def test_constant_implies_no_change(self):
        x = np.full((5, 96, 96), 110, 'u1')
        model = fit(moments(x, 0))
        out = align_predictions(cv2.cvtColor(x[0], cv2.COLOR_GRAY2BGR),
                                np.float32([[5.5, 0, 0], [0, 5.5, 0]]), model)
        self.assertEqual(out.shape, (4, 512, 512, 3))
        np.testing.assert_array_equal(out, 110)

    def test_filter_center_and_direction(self):
        x = np.random.default_rng(997).integers(0, 110, (60, 90, 3), dtype='u1')
        labels = classify(x[:, :, 0])
        self.assertTrue(np.all((labels >= 0) & (labels < CLASSES)))
        kernel = np.zeros((CLASSES, D, 4), 'f')
        kernel[:, D//2+1, 1] = 1.
        out = predict(x, (kernel, np.ones((CLASSES, 4), 'f')))
        gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
        np.testing.assert_array_equal(out[:, :-1, 1], np.diff(gray, axis=1).clip(-36., 36.))
        np.testing.assert_array_equal(out[..., 0], 0.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            classify(np.zeros((32, 32), 'f'))
        with self.assertRaises(ValueError):
            training_targets(np.zeros((4, 100, 100), 'u1'))
        with self.assertRaises(ValueError):
            fit(np.ones((2, 2)))