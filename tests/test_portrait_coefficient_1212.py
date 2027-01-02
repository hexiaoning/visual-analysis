import unittest

import cv2
import numpy as np

from portrait_coefficient_1212 import coeff, compress, estimate_quality, grain, project, spatial, steps


class CoefficientTest(unittest.TestCase):
    def test_transform(self):
        y = np.random.default_rng(2).uniform(0, 255, (512, 512)).astype('f')
        np.testing.assert_allclose(y, spatial(coeff(y)), atol=.0001)
        center = coeff(y)
        width = steps(90)*.35
        z = project(255-y, center, width)
        self.assertLessEqual(np.max(np.abs(coeff(z)-center)-width), .0003)

    def test_table_and_quality(self):
        self.assertTrue(np.all(steps(100) == 1))
        np.testing.assert_array_equal(steps(50)[0], [16, 11, 10, 16, 24, 40, 51, 61])
        pic = np.random.default_rng(3).integers(0, 256, (512, 512, 3), dtype='u1')
        pic = cv2.GaussianBlur(pic, (0, 0), 1.8)
        for q in (82, 91, 96):
            self.assertEqual(estimate_quality(compress(pic, q)), q)
        with self.assertRaises(ValueError):
            steps(0)

    def test_grain(self):
        z = np.full((512, 512, 3), 120, 'u1')
        self.assertLess(grain(z, z), .001)
        noisy = z.copy()
        noisy[::2] += 20
        self.assertGreater(grain(z, noisy), 5.)

    def test_end_to_end(self):
        from portrait_coefficient_1212 import recover, kernel, replay
        rng = np.random.default_rng(7)
        pic = rng.integers(20, 230, (512, 512, 3), dtype=np.uint8)
        pic = cv2.GaussianBlur(pic, (0, 0), 1.2)
        obs = compress(replay(pic, kernel(4., None), 1.6), 90)
        z, m = recover(obs)
        self.assertIsNotNone(z)
        self.assertEqual(z.shape, pic.shape)
        self.assertEqual(m['q'], 90)
        self.assertTrue(np.isfinite(m['compressed']))
        if m['valid']:
            self.assertLessEqual(m['peak'], 4.)