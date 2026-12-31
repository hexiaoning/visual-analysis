import unittest
import cv2
import numpy as np
from portrait_scale_residual import describe, unexplained


class ScaleResidualTest(unittest.TestCase):
    def setUp(self):
        self.base = np.full((512, 512, 3), 125, np.uint8)
        self.pic = self.base.copy()
        cv2.line(self.pic, (157, 238), (228, 238), (40,)*3, 3)
        self.x = describe(self.pic, self.base)

    def test_no_shared_detail(self):
        flat = describe(self.base, self.base)
        np.testing.assert_equal(unexplained(flat, self.x), 0.)

    def test_location_and_symmetry(self):
        shifted = describe(np.roll(self.pic, 7, axis=0), self.base)
        ab = unexplained(self.x, shifted)
        np.testing.assert_equal(ab, unexplained(shifted, self.x))
        self.assertGreater(ab[0], 5.)
        np.testing.assert_allclose(ab[1:], 0., atol=.01)

    def test_blur_and_gain(self):
        soft = cv2.GaussianBlur(self.pic, (0, 0), 2.2)
        other = cv2.addWeighted(self.pic, .58, soft, -.45, .87*125)
        self.assertLess(unexplained(self.x, describe(other, self.base)).max(), .3)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            describe(self.pic[1:], self.base)
        with self.assertRaises(ValueError):
            describe(self.pic, self.base.astype(float))
        with self.assertRaises(ValueError):
            unexplained(self.x[:1], self.x)
        self.x[1, 2, 3] = np.nan
        with self.assertRaises(ValueError):
            unexplained(self.x, self.x)

    def test_two_regions_required(self):
        from portrait_scale_residual import distinct_detail
        other = np.roll(self.pic, 7, axis=0)
        self.assertFalse(distinct_detail(self.x, describe(other, self.base)))
        paired = self.pic.copy()
        cv2.line(paired, (225, 368), (289, 368), (35,)*3, 4)
        before = describe(paired, self.base)
        after = describe(np.roll(paired, 7, axis=0), self.base)
        self.assertTrue(distinct_detail(before, after))
        self.assertTrue(distinct_detail(after, before))
        self.assertFalse(distinct_detail(before, before))