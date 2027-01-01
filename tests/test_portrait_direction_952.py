import unittest

import cv2
import numpy as np

from portrait_direction_952 import estimate, recover, fuse
from portrait_shared_observation_942 import observe


class DirectionTests(unittest.TestCase):
    def test_direction(self):
        rng = np.random.default_rng(952)
        x = np.zeros((512, 512), 'f')
        for u, v in rng.integers(0, 512, size=(130, 2)):
            cv2.circle(x, (int(u), int(v)), 19, 190., -1)
        a = estimate(cv2.GaussianBlur(x, (0, 0), 3., sigmaY=1.))
        self.assertGreater(a[0, 0], a[1, 1])
        self.assertTrue(np.all(np.linalg.eigvalsh(a) > 0.))

    def test_constant(self):
        x = np.full((512, 512, 3), 100, np.uint8)
        result, cov = recover(x)
        self.assertTrue((cov == 0.).all())
        self.assertTrue((result == 100).all())

    def test_replay(self):
        x = np.random.default_rng(13).integers(0, 256, (512, 512, 3), np.uint8)
        result, _ = recover(x)
        for q in [*result, *fuse(x, result[1], np.flip(x, 1))]:
            for a, b in zip(cv2.split(x), cv2.split(q)):
                np.testing.assert_array_equal(observe(a, 32, 32), observe(b, 32, 32))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            estimate(np.zeros((10, 10)))
