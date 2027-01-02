import unittest
import numpy as np
from portrait_exposure_modes_1116 import basis,statistics,fit,render,preserve,transplant,select,register,use_transfer,route


class ExposureTests(unittest.TestCase):
    def test_separation(self):
        gram = np.eye(6)
        target = np.ones((6,7))
        rows = [('a',gram,target),('b',gram,target)]
        model = fit(rows,'c')
        np.testing.assert_allclose(model[:,0],1/1.002,rtol=1.e-6)
        np.testing.assert_allclose(model[:,1:],0)
        held = [('c',gram,target*100),('c',gram,target*-10)]
        np.testing.assert_array_equal(model,fit(rows+held,'c'))
        with self.assertRaises(ValueError):
            fit(rows,'b')
        with self.assertRaises(ValueError):
            fit(rows+[('a',gram,target*np.nan)],'c')

    def test_modes(self):
        y = np.zeros((6,7))
        y[0]=np.arange(-3,4)
        model = fit([(i,np.eye(6),y) for i in (1,2)],3)
        self.assertGreater(abs(model[0,1]),1.)
        np.testing.assert_allclose(model[:,2:],0,atol=1.e-6)
        np.testing.assert_allclose(model[:,0],0,atol=1.e-6)

    def test_support(self):
        y = np.full((16,16),100,'f')
        raw = np.full((16,16,3),100,'uint8')
        valid = np.ones_like(y)
        valid[:6] = 0
        x = np.ones((16,16,4),'f')
        z = render(raw,valid,(x,y,y),np.eye(4,dtype='f'))
        self.assertEqual(z.shape,(8,16,16,3))
        self.assertTrue((z[:,:6]==100).all())
        self.assertLess(z[2,-1,-1,0],z[3,-1,-1,0])

    def test_invalid(self):
        y = np.zeros((512,512),'f')
        with self.assertRaises(ValueError):
            statistics((y[...,None],y,y),np.zeros((7,512,512,3),'uint8'),y)
        with self.assertRaises(ValueError):
            basis(y,y,y,y)

    def test_single_input(self):
        raw = np.full((512,512,3),104,'uint8')
        valid = np.ones(raw.shape[:2],'f')
        views = np.broadcast_to(raw,(8,*raw.shape))
        experts = np.broadcast_to(raw,(12,*raw.shape))
        donors = np.broadcast_to(raw,(16,*raw.shape))
        mat = np.eye(2,3)
        for bank in (None,donors):
            inputs = basis(raw,experts,bank,valid)
            targets = views[:7]
            a,b = statistics(inputs,targets,valid)
            self.assertEqual(a.shape,(75,75))
            self.assertEqual(b.shape,(75,7))
            np.testing.assert_allclose(a,0,atol=1.e-8)
            np.testing.assert_allclose(b,0,atol=1.e-8)
        z = transplant(raw,valid,views,experts,donors,mat)
        self.assertTrue((z==104).all())
        self.assertEqual(len(z),8)
        with self.assertRaises(ValueError):
            preserve(raw,valid,views,experts,np.zeros((2,3)))
        with self.assertRaises(ValueError):
            transplant(raw,valid,views,experts,views,mat)

    def test_invalid_expert(self):
        raw = np.zeros((512,512,3),'uint8')
        valid = np.ones(raw.shape[:2],'f')
        views = np.broadcast_to(raw,(8,*raw.shape))
        experts = np.broadcast_to(raw+255,(12,*raw.shape))
        z = preserve(raw,valid,views,experts,np.eye(2,3))
        self.assertEqual(len(z),0)
        self.assertEqual(select(raw,z,None,None)[0],[])

    def test_register(self):
        raw = np.zeros((512,512,3),'uint8')
        raw[170:285,144:223] = 190
        np.testing.assert_array_equal(register(raw,raw),raw)
        shifted = np.roll(raw,4,axis=0)
        aligned = register(raw,shifted)
        self.assertLess(abs(aligned.astype(float)-raw).sum(),
                        abs(shifted.astype(float)-raw).sum())
        with self.assertRaises(ValueError):
            register(raw[:200],raw)

    def test_route(self):
        raw = np.zeros((512,512,3),'uint8')
        cal = np.ones(9),np.ones(9)
        self.assertTrue(use_transfer(raw,.8,cal,True))
        self.assertFalse(use_transfer(raw,.6,cal,True))
        self.assertFalse(use_transfer(raw,.8,cal,False))
        self.assertFalse(use_transfer(raw,.8,(-cal[0],cal[1]),True))
        self.assertEqual(route(raw,.8,cal,[0],[1],[2]),[1])
        self.assertEqual(route(raw,.6,cal,[0],[1],[2]),[2])
        self.assertEqual(route(raw,.8,cal,[0],[],[]),[0])
        with self.assertRaises(ValueError):
            use_transfer(raw,np.nan,cal,True)