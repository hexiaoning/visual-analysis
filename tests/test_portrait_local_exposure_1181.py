import unittest
import numpy as np
from portrait_local_exposure_1181 import field,reconstruct,operators,exposure,render,BOX


class LocalExposure(unittest.TestCase):
    def test_sparse_edges(self):
        a = np.zeros((52,68),'f')
        a[10:39,15:49] = 120
        maps = field(a.shape,[12,2],.45,.2)
        op,_ = operators(maps)
        y = (op@a.ravel()).reshape(a.shape)
        mid = reconstruct(y,maps)
        self.assertLess(np.mean(abs(mid-a)),.45*np.mean(abs(y-a)))
        np.testing.assert_allclose(mid,reconstruct(y,maps[::-1]),atol=.01)

    def test_dense_integral(self):
        maps = field((19,37),[7,2],.4,.2)
        op = exposure(maps,4)
        x = np.tile(np.arange(37,dtype='f'),(19,1))
        np.testing.assert_allclose(op@np.ones(x.size),1,atol=3.e-7)
        np.testing.assert_allclose((op@x.ravel()).reshape(x.shape)[:,7:-7],x[:,7:-7],atol=1.e-5)
        with self.assertRaises(ValueError):
            exposure(maps,0)

    def test_constant(self):
        a = np.full((32,33),92,'f')
        np.testing.assert_allclose(reconstruct(a,field(a.shape,[10,-4],-.65,.3)),a,atol=.001)

    def test_bounds(self):
        raw = np.zeros((512,512,3),'uint8')
        pred = render(raw,np.full(raw[BOX].shape[:2],320,'f'))
        self.assertEqual(pred.max(),255)
        pred[BOX] = 0
        self.assertFalse(pred.any())

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            field((20,30),[1,np.inf],0,0)
        with self.assertRaises(ValueError):
            reconstruct(np.full((20,30),np.nan),field((20,30),[1,0],0,0))