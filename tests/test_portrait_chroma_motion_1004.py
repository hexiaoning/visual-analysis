import unittest

import numpy as np
from portrait_chroma_motion_1004 import D, WIDTH, CLASSES, features, planes, predict, fit, preserve, global_contrast
from portrait_sensor_fit_997 import predict as baseline


class OpponentColor(unittest.TestCase):
    def test_gray(self):
        p = np.random.default_rng(3).integers(0, 256, (48, 48), 'uint8')
        _, v = planes(np.repeat(p[..., None], 3, axis=2))
        a = features(v, np.s_[6:-6, 6:-6])
        np.testing.assert_array_equal(a[:, D:], 0)
        self.assertEqual(a.shape, (36*36, WIDTH))

    def test_constant_tint(self):
        y = np.random.default_rng(4).integers(40, 180, (40, 48), 'uint8')
        _, v = planes(np.stack((y+25, y, y-10), -1))
        a = features(v, np.s_[::3, ::3])
        np.testing.assert_array_equal(a[:, D:], 0)

    def test_matches_grayscale_model(self):
        rng = np.random.default_rng(6)
        image = rng.integers(0, 256, (64, 64, 3), 'uint8')
        weights = rng.normal(0, .001, size=(CLASSES, WIDTH, 8)).astype('f')
        weights[:, D:, :4] = 0
        gain = rng.uniform(1, 3, (CLASSES, 4)).astype('f')
        out, scale = predict(image, weights, gain)
        old = baseline(image, (weights[:, :D, :4], gain))
        np.testing.assert_allclose((out[:, :, 0]*scale).clip(-36, 36), old, atol=3.e-5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            planes(np.zeros((64, 64), 'uint8'))
        with self.assertRaises(ValueError):
            fit(np.ones((1, WIDTH, WIDTH)))

    def test_preserve_flat(self):
        a = np.full((512, 512, 3), 90, 'uint8')
        np.testing.assert_array_equal(preserve(a, a+15), np.stack([a]*4))
        with self.assertRaises(ValueError):
            preserve(a, a[:256])

    def test_global(self):
        a = np.full((512, 512, 3), 105, 'uint8')
        np.testing.assert_array_equal(global_contrast(a, a), np.stack([a]*4))
        a[210:270, 200:245] += 40
        q = global_contrast(a, a)
        np.testing.assert_array_equal(q[:, 0], np.stack([a[0]]*4))
        self.assertTrue((q[:, 230, 230, 0] > 145).all())