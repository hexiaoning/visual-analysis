import unittest
import cv2
import numpy as np

from portrait_line_motion_1064 import estimate, variants, endpoints, supported


class LineTest(unittest.TestCase):
    def test_motion_axes(self):
        x = np.random.default_rng(42).integers(0,256,(512,512,3),dtype=np.uint8)
        for axis in (0,1):
            blur = cv2.blur(x, (19,1) if axis == 0 else (1,19))
            for m in estimate(blur):
                self.assertLess(abs(m[1-axis]),2.)
                self.assertAlmostEqual(abs(m[axis]),19,delta=2.)

    def test_constant(self):
        x = np.full((512,512,3),110,np.uint8)
        for y in [*variants(x), *endpoints(x,x)]:
            np.testing.assert_array_equal(y,x)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            estimate(np.ones((512,512,3)))

    def test_no_prior_only_edges(self):
        x = np.full((512,512,3),105,np.uint8)
        proposal = np.random.default_rng(17).integers(0,256,x.shape,dtype=np.uint8)
        for y in supported(x,proposal):
            np.testing.assert_array_equal(y,x)