import unittest
from unittest.mock import patch
import numpy as np
from portrait_depth_1198 import estimate,model,render,supported,adjust


class DepthTest(unittest.TestCase):
    def setUp(self):
        self.p=np.array([256.,314.,19.,0.,7.,4.6,.25,57.,57.,22.,0.])
        self.raw=np.full((512,512,3),145,'u1')
        self.pair=np.stack([self.raw,self.raw])

    def test_measurement(self):
        y,x=np.mgrid[272:352,190:322]
        obs=model(self.p,x,y,np.arange(-3,4)[:,None,None]/7.).mean(0)
        self.raw[y,x]=np.rint(145-obs[...,None])
        p,s=estimate(self.raw,[22,0])
        self.assertTrue(supported(p,s))
        np.testing.assert_allclose(p[:4],self.p[:4],atol=.4)
        z=render(self.pair,p)
        self.assertFalse(np.array_equal(z[0],z[1]))
        np.testing.assert_array_equal(z[:,:250],self.pair[:,:250])

    def test_weak_or_collapsed(self):
        self.assertFalse(supported(self.p,.3))
        for j,value in ((2,12.),(3,5.),(7,8.),(8,np.nan)):
            p=self.p.copy()
            p[j]=value
            self.assertFalse(supported(p,.95))

    def test_keep_prior_on_duplicate(self):
        with patch('portrait_depth_1198.estimate',return_value=(self.p,.9)):
            out,m=adjust(self.raw,self.pair,[22,0],[0,1],
                         lambda raw,z:dict(ids=[0,1],links=[]))
        self.assertFalse(m['accepted'])
        np.testing.assert_array_equal(out,self.pair)

    def test_disallow_invalid(self):
        with self.assertRaises(ValueError):
            adjust(self.raw,self.pair,[22,0],[0,0],None)
        with self.assertRaises(ValueError):
            estimate(self.raw,[np.nan,1])

    def test_replacement_requires_both_input_checks(self):
        from portrait_depth_1198 import replace_ringing
        row=dict(detector=.8,feature=.97,eye=.8,train=.85,raw_eye=.8,raw_other=.8,
                 match=.98,clarity=2.,periodicity=.02,clear=True,inner=[.95]*4)
        local=dict(rows=[row]*4,links=[])
        motion=dict(rows=[dict(row,periodicity=.062,match=.9,feature=.9)]*12)
        self.assertEqual(replace_ringing([1,3],motion,local),[0])
        self.assertEqual(replace_ringing([16],motion,local),[])
        motion['rows'][1]=dict(motion['rows'][1],match=.99)
        self.assertEqual(replace_ringing([1,3],motion,local),[])
        motion['rows'][1]=dict(motion['rows'][3],periodicity=.03)
        self.assertEqual(replace_ringing([1,3],motion,local),[])