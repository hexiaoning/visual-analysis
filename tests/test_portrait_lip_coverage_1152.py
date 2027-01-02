import unittest
import numpy as np
from portrait_lip_coverage_1152 import generate, separation, select, mouth_guide
from portrait_patch_posterior_1142 import patches, disagreement


class LipTests(unittest.TestCase):
    def setUp(self):
        self.obs = np.full((32,32,3),128,np.uint8)
        self.seeds = np.full((7,512,512,3),128,np.uint8)

    def test_separate(self):
        z = generate(self.obs,self.seeds,lambda x:x)
        a,b,c = separation(z)
        self.assertAlmostEqual(a[0,4],0)
        self.assertGreater(b[0,4],.30)
        self.assertGreater(c[0,4],6)
        ids,old = select(self.obs,z,np.ones(25),np.ones(25))
        self.assertEqual(old,[0])
        self.assertGreater(len(ids),1)
        self.assertTrue(set(ids)<=set([0,3,4]))
        self.assertEqual(select(self.obs,z,np.zeros(25),np.ones(25)),([],[]))

    def test_factorization(self):
        z = generate(self.obs,self.seeds,lambda x:x)
        z[6,370,250]=0
        with self.assertRaises(ValueError):
            separation(z)
        with self.assertRaises(ValueError):
            select(self.obs,np.zeros_like(z),np.ones(25),np.ones(25))

    def test_legacy(self):
        rng = np.random.default_rng(42)
        self.seeds[:] = rng.integers(0,256,self.seeds.shape,dtype=np.uint8)
        z = generate(self.obs,self.seeds,lambda x:x)
        d,_,_ = separation(z)
        for j,k in [(0,1),(0,5),(3,14),(23,12),(19,20)]:
            self.assertAlmostEqual(d[j,k],disagreement(patches(z[j]),patches(z[k])),places=5)

    def test_unchanged(self):
        a = mouth_guide(self.seeds[0],0)
        np.testing.assert_array_equal(a[:304],128)
        np.testing.assert_array_equal(self.seeds,128)
        with self.assertRaises(ValueError):
            mouth_guide(self.seeds[0],-1)