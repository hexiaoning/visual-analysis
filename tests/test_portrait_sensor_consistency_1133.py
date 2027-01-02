import unittest

import cv2
import numpy as np

from portrait_sensor_consistency_1133 import grid, learned, operators, proposals, transfer


class SensorTests(unittest.TestCase):
    def test_flat_fallback(self):
        image = np.full((512, 512, 3), 100, np.uint8)
        self.assertIsNone(grid(image)[0])
        for candidates, meta in (proposals(image, image), transfer(image, image, ())):
            np.testing.assert_array_equal(candidates, image[None])
            self.assertIsNone(meta['size'])

    def test_alias_phase(self):
        a, inv, area = operators(80, 1.7)
        x = np.random.default_rng(12).uniform(50, 200, (80, 80)).astype('f')
        y = a@x@a.T
        self.assertLess(np.abs(inv@y@inv.T-x).mean(), .3)
        np.testing.assert_allclose(area.sum(1), 1., atol=1e-5)
        self.assertEqual(grid(cv2.cvtColor(y.astype('uint8'), cv2.COLOR_GRAY2BGR))[0], 80)

    def test_patch_coordinates(self):
        weights = [np.zeros(s, 'f') for s in ((128, 26), 128, (128, 128), 128, (64, 128), 64)]
        x = np.arange(64*64, dtype='f').reshape(64, 64)
        y = learned(x, weights)
        np.testing.assert_array_equal(y, x.repeat(8, 0).repeat(8, 1))
        weights[-1][0] = np.nan
        with self.assertRaises(ValueError):
            learned(x, weights)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            operators(0, 1.)
        with self.assertRaises(ValueError):
            grid(np.zeros((512, 512), np.uint8))