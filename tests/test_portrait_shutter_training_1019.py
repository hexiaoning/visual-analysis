import unittest

import numpy as np

from portrait_shutter_training_1019 import residual_pair


class ResidualPair(unittest.TestCase):
    def test_replay_and_polarity(self):
        rng = np.random.default_rng(1019)
        img = rng.integers(0, 256, (512, 512, 3), dtype='uint8')
        endpoints = rng.random((2, 512, 512), dtype='f')*255
        a, b = residual_pair(img, endpoints)
        c, d = residual_pair(img, endpoints[::-1])
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_array_equal(a.astype('i')+b, 2*img.astype('i'))
        np.testing.assert_array_equal(a, d)
        np.testing.assert_array_equal(b, c)
        np.testing.assert_array_equal(img[:25], b[:25])

    def test_illumination(self):
        img = np.full((512, 512, 3), 100, 'uint8')
        endpoints = np.zeros((2, 512, 512), 'f')
        endpoints[1] = 60
        a, b = residual_pair(img, endpoints)
        np.testing.assert_array_equal(a, img)
        np.testing.assert_array_equal(b, img)
        endpoints[0, 100, 100] = np.nan
        with self.assertRaises(ValueError):
            residual_pair(img, endpoints)

    def test_registration(self):
        import cv2
        from portrait_register_1019 import correct
        img = np.full((512, 512, 3), 90, 'uint8')
        cv2.circle(img, (260, 230), 40, (255, 200, 210), -1)
        prior = np.roll(img, 6, axis=1)
        np.testing.assert_array_equal(correct(img, img), img)
        result = correct(img, prior)
        self.assertLess(cv2.norm(result, img), cv2.norm(prior, img))
        np.testing.assert_array_equal(result[0], prior[0])
        with self.assertRaises(ValueError):
            correct(img[1:], prior)