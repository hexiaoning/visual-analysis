import unittest
import cv2
import numpy as np
from portrait_eye_direction import centers, coherent, shifted


class EyeDirectionTest(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512, 512, 3), 140, np.uint8)
        for x in (195, 317):
            cv2.circle(self.pic, (x, 239), 7, (20,)*3, -1)

    def test_displacement(self):
        original = self.pic.copy()
        left, right = [shifted(self.pic, dx) for dx in (-8, 8)]
        self.assertTrue(coherent(left, right))
        self.assertTrue(coherent(right, left))
        np.testing.assert_array_equal(self.pic, original)
        for x in (195, 317):
            np.testing.assert_array_equal(right[232:247, x+1:x+16], original[232:247, x-7:x+8])
        np.testing.assert_array_equal(right[280:], original[280:])
        np.testing.assert_array_equal(shifted(original, 0), original)

    def test_opposite_motion(self):
        p = shifted(self.pic, -8)
        p[:, 256:] = shifted(self.pic, 8)[:, 256:]
        self.assertFalse(coherent(self.pic, p))

    def test_no_dark_core(self):
        flat = np.full_like(self.pic, 128)
        np.testing.assert_array_equal(shifted(flat, 9), flat)
        self.assertFalse(coherent(self.pic, flat))

    def test_invalid(self):
        for dx in (10, -10, float("nan")):
            with self.assertRaises(ValueError):
                shifted(self.pic, dx)
        with self.assertRaises(ValueError):
            centers(self.pic[1:])