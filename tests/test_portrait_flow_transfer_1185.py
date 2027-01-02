import unittest
import numpy as np
import cv2
from portrait_flow_transfer_1185 import features,fit,infer,design,modes,variations


class FlowTransfer(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_linear(self):
        rng = np.random.default_rng(185)
        x = rng.normal(size=(3,64,64,32)).astype('f')
        y = np.repeat(3*x[:,None,:,:,:2],7,axis=1)
        w = fit([(x,y)])
        np.testing.assert_allclose(design(x).shape,(3,64,64,97))
        self.assertLess(np.mean(abs(design(x)@w-3*x[...,:2])),.1)

    def test_static(self):
        a = np.full((512,512,3),129,'u1')
        seq = np.stack([a]*7)
        z,f = infer(a,seq,np.zeros((97,2),'f'))
        self.assertEqual(z.shape,(18,*a.shape))
        self.assertTrue((z==129).all())
        self.assertTrue((f==0).all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            features(np.zeros((512,512,3),'u1'),np.zeros((6,512,512,3),'u1'))
        with self.assertRaises(ValueError):
            fit([(np.zeros((3,64,64,32)),np.full((3,7,64,64,2),np.nan))])

    def test_reverse(self):
        a = np.random.default_rng(185).integers(0,255,(512,512,3),'u1')
        seq = np.stack([np.roll(a,j,1) for j in range(-3,4)])
        np.testing.assert_allclose(features(a,seq),features(a,seq[::-1])[::-1])

    def test_coherent_residual(self):
        x = np.zeros((3,64,64,32),'f')
        y = np.zeros((3,7,64,64,2),'f')
        y[...,0] = np.arange(-3,4)[None,:,None,None]
        b = modes([(x,y)],np.zeros((97,2),'f'))
        np.testing.assert_allclose(abs(b[0,...,0]),np.std(np.repeat(np.arange(-3,4),3),ddof=1),atol=.001)
        self.assertLess(abs(b[1:]).max(),.001)

    def test_zero_variation(self):
        seq = np.full((7,512,512,3),101,'u1')
        z = variations(seq,np.zeros((3,64,64,2),'f'),np.zeros((3,34,36,2),'f'))
        self.assertEqual(z.shape,(18,512,512,3))
        self.assertTrue((z==101).all())