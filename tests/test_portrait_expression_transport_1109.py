import unittest
import cv2
import numpy as np
from portrait_expression_transport_1109 import bank, endpoints, search


class ExpressionTransport(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(42).integers(0,256,(512,512,3),'uint8')
        self.b = cv2.flip(self.a,1)
        self.valid = np.ones((512,512),'f')

    def test_reverse(self):
        modes = bank()
        np.testing.assert_array_equal(modes[1:65],-modes[65:])
        a,b = endpoints(self.a,self.b,modes[4])
        d,c = endpoints(self.b,self.a,-modes[4])
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)

    def test_no_motion(self):
        a,b = endpoints(self.a,self.b,np.zeros(6))
        np.testing.assert_array_equal(a,self.a)
        np.testing.assert_array_equal(b,self.b)
        _,loss = search(a,a,a,self.valid)
        self.assertEqual(loss.argmin(),0)
        self.assertEqual(loss[0],1.)

    def test_replay(self):
        x,y = [cv2.GaussianBlur(a,(0,0),4.) for a in (self.a,self.b)]
        a,b = endpoints(x,y,bank()[16])
        raw = cv2.addWeighted(a,.5,b,.5,0.)
        _,loss = search(raw,x,y,self.valid)
        self.assertLess(loss.min(),loss[0])
        self.assertEqual(loss.argmin(),16)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            search(self.a,self.a,self.b,self.valid*0)
        with self.assertRaises(ValueError):
            search(self.a[1:],self.a,self.b,self.valid)
        with self.assertRaises(ValueError):
            endpoints(self.a,self.b,np.full(6,np.nan))