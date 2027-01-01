import unittest
import numpy as np
from portrait_cross_source_1054 import descriptor,neighbors,render,structure,limit_source
from portrait_preimage import BlockMeanCamera


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.obs=np.full((16,16,3),110,'uint8')
        self.seed=np.full((512,512,3),110,'uint8')

    def test_neighbors(self):
        q=descriptor(self.obs)
        a,b=neighbors(self.obs,np.stack([q]*5))
        self.assertNotEqual(a,b)
        with self.assertRaises(ValueError):
            neighbors(self.obs,np.full((5,len(q)),np.nan))

    def test_replay(self):
        cam=BlockMeanCamera(32)
        pair=np.random.default_rng(54).integers(0,256,(2,512,512,3),dtype=np.uint8)
        for f in (render,structure):
            views=f(self.obs,self.seed,pair)
            self.assertEqual(len(views),5)
            self.assertTrue(all(cam.contains(self.obs,x)for x in views))
        self.assertTrue((structure(self.obs,self.seed,pair)==110).all())

    def test_avoid_source_drift(self):
        row=dict(clear=True,detector=.8,eye=.9,train=.9)
        record=dict(rows=[row]*5,links=[[0,1],[0,2],[1,2],[3,4]])
        s=np.zeros((2,5))
        s[1,1]=.45
        self.assertEqual(limit_source(record,s)['ids'],[0,2])
        with self.assertRaises(ValueError):
            limit_source(record,s[:1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            descriptor(self.seed)