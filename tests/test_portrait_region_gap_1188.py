import unittest
import numpy as np
from portrait_region_gap_1188 import fit, generate, profiles


class EdgeProfiles(unittest.TestCase):
    def setUp(self):
        self.q = np.full((512,512,3),100,'u1')
        self.mask = np.ones((512,512),bool)

    def test_flat(self):
        w = fit([(self.q,np.stack([self.q]*7),self.mask)])
        np.testing.assert_array_equal(generate(self.q,w),np.stack([self.q]*5))

    def test_trim_and_flip(self):
        self.q[:,256:] = 190
        refs = np.stack([np.roll(self.q,i,axis=1) for i in range(-3,4)])
        w = fit([(self.q,refs,self.mask)])
        w2 = fit([(self.q,refs[::-1],self.mask)])
        np.testing.assert_array_equal(w,w2)
        a = generate(self.q,w)
        self.assertGreater(np.abs(a[1].astype(float)-a[2]).max(),10)
        self.assertLess(np.abs(a[1].astype(float)-generate(self.q[:,::-1],w)[2,:,::-1]).max(),2)
        self.assertEqual(a.dtype,np.uint8)

    def test_input(self):
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            fit([(self.q,np.stack([self.q]*7),~self.mask)])
        with self.assertRaises(ValueError):
            profiles(self.q[:,:,0])
        with self.assertRaises(ValueError):
            generate(self.q,np.full((32,3),np.nan))

    def test_glare(self):
        from portrait_region_gap_1188 import relight
        self.q[247:254,192:200] = 255
        a = relight(self.q)
        self.assertEqual(a.shape,(4,512,512,3))
        self.assertLess(a[1,250,196,0],a[0,250,196,0])
        self.assertEqual(a.dtype,np.uint8)