import unittest
import numpy as np
from portrait_sensor_expert_1114 import (
    crop, experts, combine, unstable, project, locate, choose, reinforce)


class SensorExpert(unittest.TestCase):
    def setUp(self):
        self.pic = np.random.default_rng(42).integers(0,256,(512,512,3),'uint8')
        self.mask = np.ones((512,512),'f')

    def test_center(self):
        for scale in (1.,.75,1.35):
            patch,back = crop(self.pic,np.eye(2,3),scale)
            self.assertEqual(patch.shape,(256,256,3))
            np.testing.assert_allclose(back@[127.5,127.5,1],[256,280])

    def test_mirror(self):
        def run(x):
            return np.concatenate([x,x],1)
        for flip in (False,True):
            d = experts(self.pic,self.pic,np.eye(2,3),self.mask,run,.75,flip)
            np.testing.assert_array_equal(d,0.)

    def test_identity(self):
        d = locate(self.pic,self.pic,self.pic,self.mask)
        np.testing.assert_array_equal(d,0)
        np.testing.assert_array_equal(project(self.pic,self.mask,d[0]),self.pic)

    def test_chroma(self):
        pic=self.pic.copy()
        pic[64:96,64:96]=[0,255,255]
        self.assertTrue(unstable(self.pic,pic))
        self.assertFalse(unstable(self.pic,self.pic))
        r=dict(clear=True,eye=.95,train=.96,detector=.9)
        self.assertEqual(choose(self.pic,[pic,self.pic],[r,r],self.mask),[1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            crop(self.pic,np.zeros((2,3)),1)
        with self.assertRaises(ValueError):
            combine(self.pic,self.pic,self.pic,self.mask)
        with self.assertRaises(ValueError):
            reinforce(self.pic,self.pic,self.mask)