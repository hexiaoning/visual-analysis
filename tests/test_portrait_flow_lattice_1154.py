import unittest
import numpy as np
import cv2
from portrait_flow_lattice_1154 import Family, code, estimate, regress, proposals
from portrait_preimage import BlockMeanCamera


class FlowLatticeTests(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(12).integers(0,256,(512,512,3),dtype=np.uint8)
        self.obs = BlockMeanCamera(16).forward(self.p)
        self.f = Family(self.obs,self.p)

    def test_zero(self):
        for s in (2,4,8,16,32):
            key = code(np.zeros((288,320,3)),s)
            np.testing.assert_array_equal(self.f.render(key),self.p)

    def test_replay(self):
        z = np.random.default_rng(3).normal(size=(288,320,3))*20
        x = self.f.render(code(z,2))
        self.assertTrue(self.f.camera.contains(self.obs,x))
        fixed = self.f.render(code(z,2),lock_background=True)
        self.assertTrue(self.f.camera.contains(self.obs,fixed))
        np.testing.assert_array_equal(fixed[:160],self.p[:160])
        np.testing.assert_array_equal(fixed[160:448,96:416],x[160:448,96:416])

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.f.render(np.full((72,80,3),-128,'int8'))
        with self.assertRaises(ValueError):
            code(np.zeros((288,320,3)),0)
        with self.assertRaises(ValueError):
            regress([])

    def test_translation(self):
        cv2.setNumThreads(1)
        z = estimate(self.p,np.roll(self.p,-2,axis=1))
        self.assertAlmostEqual(float(np.median(z[...,0])),2,delta=.4)

    def test_predict(self):
        a = np.zeros((288,320,3),'f')
        w = regress([(self.obs,self.p,a)])
        for x in proposals(self.obs,self.p,w):
            np.testing.assert_array_equal(x,self.p)