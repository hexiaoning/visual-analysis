import unittest

import cv2
import numpy as np

from portrait_local_shape import alternatives, displacements


class ShapeTests(unittest.TestCase):
    def test_flat(self):
        pic = np.full((512, 512, 3), 127, np.uint8)
        variants = list(alternatives(pic))
        self.assertEqual(len(variants), 4)
        for variant in variants:
            np.testing.assert_array_equal(variant, pic)

    def test_monotonic_coordinates(self):
        pic = np.random.default_rng(841).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        dx, dy = displacements(pic)
        self.assertLess(abs(dx).max(), 8.)
        self.assertLess(abs(dy).max(), 7.)
        for x in [dx, -dx]:
            for y in [dy, -dy]:
                xy, xx = np.gradient(x)
                yy, yx = np.gradient(y)
                self.assertGreater(((1+xx)*(1+yy)-xy*yx).min(), 0.)

    def test_changes_without_mutating_input(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        cv2.rectangle(pic, (170, 235), (215, 249), (200,)*3, -1)
        original = pic.copy()
        self.assertEqual(len({x.tobytes() for x in alternatives(pic)}), 4)
        np.testing.assert_array_equal(pic, original)

    def test_wrong_input(self):
        with self.assertRaises(ValueError):
            displacements(np.zeros((256, 256, 3), np.uint8))