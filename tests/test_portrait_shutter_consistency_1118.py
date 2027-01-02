import unittest

import numpy as np
from portrait_shutter_consistency_1118 import (transfer,track,estimate,recover,
                                              constrain,guided)


class ShutterTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512,512,3),130,'uint8')
        self.valid = np.ones((512,512),'f')

    def test_shutter(self):
        x = np.random.default_rng(118).normal(size=(80,80))
        h = transfer(x.shape,(14,-7))
        np.testing.assert_allclose(h,transfer(x.shape,(-14,7)))
        predicted = np.fft.irfft2(np.fft.rfft2(x)*h,s=x.shape)
        target = np.mean([np.roll(x,(-k,2*k),axis=(0,1)) for k in range(-3,4)],0)
        np.testing.assert_allclose(predicted,target,atol=1.e-10)

    def test_rigid_translation(self):
        x = np.random.default_rng(5).integers(0,256,self.raw.shape,dtype='uint8')
        seq = np.stack([np.roll(x,(3*k,k),axis=(0,1)) for k in range(-3,4)])
        p = track(seq)
        np.testing.assert_allclose(p,np.arange(-3,4)[:,None]*[1,3],atol=.2)
        np.testing.assert_allclose(track(seq[::-1]),p[::-1],atol=.1)

    def test_no_tracks(self):
        with self.assertRaises(ValueError):
            track(np.stack([self.raw]*7))

    def test_dc(self):
        for fn in (recover,constrain):
            args = (self.raw,self.raw,self.valid) if fn is recover else (self.raw,self.valid,self.raw)
            out = fn(*args,(2.,13.))
            np.testing.assert_array_equal(out,self.raw)
            with self.assertRaises(ValueError):
                fn(*args,(np.nan,0.))

    def test_unsupported(self):
        dark = self.raw-20
        self.valid[:]=0
        np.testing.assert_array_equal(recover(self.raw,dark,self.valid,(4,1)),dark)
        np.testing.assert_array_equal(constrain(self.raw,self.valid,dark,(4,1)),dark)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            estimate(self.raw,self.valid,count=0)
        with self.assertRaises(ValueError):
            guided(self.raw,self.valid,np.stack([self.raw]*4),lambda q:q)