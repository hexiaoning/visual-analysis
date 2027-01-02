import unittest
import numpy as np
from portrait_exposure_shear_1177 import transfer,recover


class RelativeMotion(unittest.TestCase):
    def test_turn(self):
        span = np.array([12.,0.])
        q = np.zeros((32,32,2),'f')
        q[...,0] = 3.
        field = transfer((span,q),[0.,-24.])
        np.testing.assert_allclose(field[...,1],-6.,atol=1.e-5)
        self.assertEqual(0,np.count_nonzero(field[...,0]))
        with self.assertRaises(ValueError):
            transfer((span*0,q),[0.,3.])

    def test_static(self):
        raw = np.random.default_rng(1177).integers(256,size=(512,512,3),dtype='u1')
        zero = np.zeros((512,512,2),'f')
        for taps in (7,15):
            pics,error = recover(raw,[0,0],zero,steps=2,taps=taps)
            for x in pics:
                np.testing.assert_array_equal(x,raw)
            self.assertLess(error,.001)

    def test_reverse(self):
        raw = np.random.default_rng(17).integers(256,size=(512,512,3),dtype='u1')
        y,x = np.indices((512,512),dtype='f')
        q = np.stack([x-256,y-256],axis=-1)/32.
        a,_ = recover(raw,[8,1],q,steps=2)
        b,_ = recover(raw,[-8,-1],-q,steps=2)
        self.assertLess(np.abs(a.astype(float)-b[::-1]).mean(),.001)
        with self.assertRaises(ValueError):
            recover(raw,[float('nan'),1],q)

    def test_shutter_selection(self):
        from portrait_exposure_shear_1177 import coherent
        pics = np.full((12,512,512,3),127,'u1')
        row = dict(match=.95,feature=.95,clarity=1.,detector=.9,eye=.9,train=.9,
                   raw_eye=.9,raw_other=.9,inner=[.95]*4,clear=True)
        report = dict(rows=[row]*12,links=[(0,6),(6,8)])
        self.assertEqual(coherent(pics,report,[[0.,0.,v] for v in [3,3,1,1]]),[6,8])
        self.assertEqual(coherent(pics,report,[[0.,0.,v] for v in [1,1,3,3]]),[0])