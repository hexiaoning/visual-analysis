import unittest
import numpy as np
import cv2

from portrait_fft_pair_1066 import combine,compact


class FFTTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.random.default_rng(1066).integers(0,256,(512,512,3),dtype=np.uint8)
        self.low = cv2.resize(self.raw.astype('f'),(256,256),interpolation=cv2.INTER_AREA)/255

    def test_zero_change(self):
        for x in combine(self.raw,np.stack([self.low,self.low])):
            np.testing.assert_array_equal(x,self.raw)
        x = next(compact(self.raw,np.zeros((1,128,128,3),'f')))
        np.testing.assert_array_equal(x,self.raw)

    def test_opposite_changes(self):
        d = np.random.default_rng(12).normal(0,.1,self.low.shape)
        views = list(combine(self.raw,np.stack([self.low+d,self.low-d])))
        self.assertEqual(len(views),5)
        np.testing.assert_array_equal(views[2],self.raw)
        self.assertFalse(np.array_equal(views[0],views[1]))

    def test_bad(self):
        with self.assertRaises(ValueError):
            list(combine(self.raw,np.full((2,256,256,3),np.nan)))
        with self.assertRaises(ValueError):
            list(compact(self.raw,self.low))