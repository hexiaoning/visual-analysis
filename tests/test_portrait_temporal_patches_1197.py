import unittest
import numpy as np
from portrait_temporal_patches_1197 import examples,train,predict,spectral,reinforce


class ExposurePatches(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(211)
        self.pic = self.rng.integers(20,225,(512,512,3),dtype='u1')
        self.local = np.stack([np.roll(self.pic,v,axis=1) for v in (-2,2,-1,1)])

    def test_order_invariant(self):
        raw = self.local[:2].copy()
        expected = spectral(raw,self.local,.25,1.)
        np.testing.assert_array_equal(spectral(raw[::-1],self.local,.25,1.),expected[::-1])
        np.testing.assert_array_equal(spectral(raw,self.local[::-1][[2,3,0,1]],.25,1.),expected)

    def test_constant_and_bad_inputs(self):
        x = np.zeros((8,98),'f')
        y = np.zeros((8,4),'f')
        params = train([(x,y)],steps=2)
        base = np.full_like(self.pic,100)
        views = reinforce(base,predict(base,params))
        self.assertTrue((views==100).all())
        with self.assertRaises(ValueError):
            examples(base,views,np.zeros(base.shape[:2],bool))
        with self.assertRaises(ValueError):
            spectral(views[:2],views,np.nan,1.)
        with self.assertRaises(ValueError):
            spectral(views[:2],views,.25,0.)

    def test_training_reflection(self):
        x,y = examples(self.pic,self.local,np.ones((512,512),bool))
        mid = len(x)//2
        np.testing.assert_array_equal(y[mid:],y[:mid,::-1])
        np.testing.assert_array_equal(x[mid:],x[:mid].reshape(mid,2,7,7)[:,:,:,::-1].reshape(mid,-1))

    def test_local_evidence(self):
        from portrait_temporal_patches_1197 import prefer_local
        row = dict(detector=.8,feature=.97,eye=.8,train=.85,raw_eye=.8,raw_other=.8,
                   match=.98,clarity=2.,periodicity=.02,clear=True,inner=[.95]*4)
        local = dict(rows=[row]*4,links=[])
        pair = dict(rows=[dict(row,feature=.7,match=.8)]*2,links=[])
        self.assertEqual(prefer_local(pair,local),[0])
        pair['rows'][1]=row
        self.assertEqual(prefer_local(pair,local),[])
        pair['rows'][1]=pair['rows'][0]
        local['rows']=[dict(row,clear=False)]*4
        self.assertEqual(prefer_local(pair,local),[])