import unittest
import numpy as np
from portrait_sharpness_controls_1067 import descriptor,fit,score,sharpen


class ClarityTest(unittest.TestCase):
    def test_flat(self):
        x = np.full((512,512),60,np.uint8)
        np.testing.assert_array_equal(x,sharpen(x,2.,1.))
        self.assertTrue(np.isfinite(descriptor(x)).all())

    def test_calibration(self):
        x = np.random.default_rng(4).integers(0,256,(512,512),dtype=np.uint8)
        y = np.full_like(x,80)
        w = fit([descriptor(x)]*4,[descriptor(y)]*4)
        self.assertGreater(score(x,w),0)
        self.assertLess(score(y,w),0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            descriptor(np.zeros((512,512)))
        with self.assertRaises(ValueError):
            fit(np.ones((4,3)),np.ones((4,3)))
        with self.assertRaises(ValueError):
            fit(np.ones((4,3)),np.full((4,3),np.inf))