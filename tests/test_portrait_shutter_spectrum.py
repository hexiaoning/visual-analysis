import unittest

import cv2
import numpy as np

from portrait_shutter_spectrum import estimate, invert


class ShutterTest(unittest.TestCase):
    def test_known_shutter(self):
        noise = np.random.default_rng(42).integers(0, 256, (512, 512), dtype=np.uint8)
        for size in ((15, 1), (1, 15), (9, 1), (1, 9)):
            x = cv2.blur(noise, size)
            v = estimate(x)
            self.assertEqual(v.shape, (3, 2))
            np.testing.assert_allclose(abs(v[0]), size, atol=2)
            self.assertGreaterEqual(np.linalg.norm(v[1]-v[0]), 4)
            bgr = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
            np.testing.assert_array_equal(invert(bgr, v[0]), invert(bgr, -v[0]))

    def test_flat_and_invalid(self):
        photo = np.full((512, 512, 3), 113, dtype=np.uint8)
        np.testing.assert_array_equal(invert(photo, [10, 5]), photo)
        for v in ([41, 0], [0, np.nan], [1]):
            with self.assertRaises(ValueError):
                invert(photo, v)
        with self.assertRaises(ValueError):
            estimate(photo)
