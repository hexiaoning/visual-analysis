import unittest

import cv2
import numpy as np

from portrait_quantized_optics_1211 import block_signal, constrain, kernel, reconstruct, restore
from portrait_radiometric_bank_1210 import replay


class CompressionTest(unittest.TestCase):
    def test_block_detection(self):
        pic = np.random.default_rng(9).integers(0, 255, (512, 512, 3), dtype='u1')
        pic = cv2.GaussianBlur(pic, (0, 0), 2.2)
        self.assertLess(block_signal(pic), .12)
        jpeg = cv2.imdecode(cv2.imencode('.jpg', pic, [1, 90])[1], 1)
        self.assertGreater(block_signal(jpeg), .12)
        with self.assertRaises(ValueError):
            block_signal(pic[:30])

    def test_local_repair(self):
        pic = np.full((512, 512, 3), 95, 'u1')
        z = pic.copy()
        z[:2, :2, 0] = 190
        z[200:203, 201:204, 1] = 55
        for angle in (None, .4):
            psf = kernel(4., angle)
            result = constrain(pic, z, psf, 1.5)
            self.assertLessEqual(cv2.absdiff(replay(result, psf, 1.5), pic).max(), 4)
            np.testing.assert_array_equal(result[230:], z[230:])
            np.testing.assert_array_equal(result[..., 2], z[..., 2])

    def test_abstain(self):
        pic = np.zeros((512, 512, 3), 'u1')
        z, meta = reconstruct(pic)
        self.assertIsNone(z)
        self.assertFalse(meta['valid'])
        with self.assertRaises(ValueError):
            restore(pic, kernel(4., None), 1.5, noise_gain=-1.)