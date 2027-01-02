import unittest
import numpy as np
from portrait_inverse_map_1149 import H,W,ROI,field,fit,basis,linearize,variants,coupled
from portrait_preimage import BlockMeanCamera


class InverseTests(unittest.TestCase):
    def setUp(self):
        self.cam = BlockMeanCamera(16)
        y,x = np.indices((512,512),dtype='f')
        self.pic = np.uint8(120+60*np.sin(x/11)+40*np.sin(y/7))
        self.pic = self.pic[...,None].repeat(3,2)
        self.obs = self.cam.forward(self.pic)

    def test_jacobian(self):
        y,x = np.indices((512,512),dtype='f')
        grid = np.stack([x,y],2)[ROI]
        weights,ids,scale = basis()
        j = linearize(2*x-3*y,grid,weights,ids)
        a = np.random.default_rng(2).normal(size=j.shape[1])
        offset = field(a)
        expected = (offset[...,0]*2-offset[...,1]*3).reshape(H,16,W,16).mean((1,3))
        np.testing.assert_allclose(j@a,expected.ravel(),atol=1e-5)

    def test_direction(self):
        obs = self.cam.forward(np.roll(self.pic,-3,axis=1))
        _,state,cov = fit(obs,self.pic)
        self.assertGreater(field(state)[50:-50,50:-50,0].mean(),2)
        np.testing.assert_allclose(cov,cov.T,atol=1e-7)
        self.assertGreater(np.linalg.eigvalsh(cov).min(),-1e-7)

    def test_replay(self):
        bank = list(variants(self.obs,self.pic))
        self.assertEqual(len(bank),10)
        self.assertTrue(all(self.cam.contains(self.obs,x) for x in bank))
        self.assertFalse(np.array_equal(bank[2],bank[3]))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            fit(self.obs[:16],self.pic)
        with self.assertRaises(ValueError):
            fit(self.obs,self.pic,exposure=0)

    def test_coupled(self):
        bank = list(coupled(self.obs,self.pic))
        self.assertEqual(len(set(x.tobytes() for x in bank)),8)
        self.assertTrue(all(self.cam.contains(self.obs,x) for x in bank))