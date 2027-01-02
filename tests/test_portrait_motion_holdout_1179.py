import unittest
from unittest.mock import patch
import numpy as np
import portrait_motion_holdout_1179 as m


class MotionHoldout(unittest.TestCase):
    def setUp(self):
        self.raw = np.zeros((512,512,3),np.uint8)
        self.base = np.zeros((12,*self.raw.shape),np.uint8)
        self.extra = np.full((4,*self.raw.shape),20,np.uint8)

    def test_routes(self):
        for ids,route in [([0,1],1),([3,2],1),([0,2],0),([2],0),([],0)]:
            with self.subTest(ids=ids), patch.object(m,'assess',side_effect=[{},{}]), \
                    patch.object(m,'rank',side_effect=[[1,5],ids]):
                report = m.select(self.raw,self.base,self.extra,None,None,None)
                self.assertEqual(report['route'],route)
                self.assertEqual(report['ids'],ids if route else [1,5])

    def test_reject_invalid_pool(self):
        for pool in (self.extra[:3],self.extra.astype('f')):
            with self.assertRaises(ValueError):
                m.select(self.raw,self.base,pool,None,None,None)

    def test_empty_and_endpoint_outputs(self):
        self.extra[2] = 35
        for ids in ([],[2,3]):
            with patch.object(m,'baseline',return_value=self.base), \
                    patch.object(m,'endpoints',return_value=self.extra), \
                    patch.object(m,'assess',side_effect=[{},{}]), \
                    patch.object(m,'rank',side_effect=[[],ids]):
                out,_ = m.infer(self.raw,None,None,None,None,None,None)
                np.testing.assert_array_equal(out,self.extra[ids])

    def test_inverse_horizontal_flip(self):
        self.base[5,:,:50] = 150
        with patch.object(m,'bank',return_value=(self.base[:6],None)), \
                patch.object(m,'guided',side_effect=lambda p,v:v):
            out = m.baseline(self.raw,None,lambda x:x)
        np.testing.assert_array_equal(out[1],m.condition(self.base[5],False))