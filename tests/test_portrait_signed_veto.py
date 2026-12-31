import unittest
import numpy as np
import cv2
from portrait_signed_veto import signed_detail
from portrait_scale_residual import describe, distinct_detail


class SignedTest(unittest.TestCase):
    def test_opposite_motion(self):
        _, x = np.mgrid[:512, :512]
        base = np.repeat((128+50*np.cos(x/7)).round().astype('uint8')[..., None], 3, 2)
        shift = np.repeat((20*np.sin(x/7)).round().astype('int16')[..., None], 3, 2)
        a, b = [(base+i*shift).astype('uint8') for i in (1, -1)]
        self.assertFalse(distinct_detail(describe(a, base), describe(b, base)))
        self.assertTrue(signed_detail(a, b, base))
        self.assertTrue(signed_detail(b, a, base))

    def test_blur_and_copy(self):
        a = np.random.default_rng(1).integers(20, 220, (512, 512, 3), dtype=np.uint8)
        b = cv2.GaussianBlur(a, (0, 0), 2.4)
        mid = ((a.astype(int)+b)//2).astype('uint8')
        c = (2*mid.astype(int)-a).astype('uint8')
        self.assertFalse(signed_detail(a, c, mid))
        self.assertFalse(signed_detail(a, a, a))
