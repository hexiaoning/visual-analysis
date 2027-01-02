import unittest

import numpy as np
from portrait_center_retention_1122 import suppress_peaks, contrast_pair, extend, retain, spacing_field
from portrait_strip_camera_1119 import observe, project


class CenterRetention(unittest.TestCase):
    def test_qualified_center_survives_disconnected_extremes(self):
        self.assertEqual(retain([1,2,5,6,7,8],[1]*6,.6,[(2,5)]),[0])
        self.assertEqual(retain([1,2,5,6,7,8],[.4,1,1,1,1,1],.6,[(2,5)]),[1])

    def test_maximal_clique_conditioned_on_center(self):
        scores = [1,2,5,6,7,8]
        edges = [(0,2),(0,3),(0,5),(2,3),(2,5)]
        self.assertEqual(retain(scores,[1]*6,.6,edges),[0,2,5])
        self.assertEqual(retain(scores,[1]*6,.6,[(0,2),(0,5)]),[0,5])
        self.assertEqual(retain(scores,[1]*6,.6,[(0,2),(0,4),(2,4)]),[0,4])
        self.assertEqual(retain([None]*6,[1]*6,.6,edges),[])
        self.assertEqual(retain([None,None,5,6,7,8],[1]*6,.6,edges),[2,5])

    def test_invalid(self):
        for edges in [[(-1,3)],[(0,6)],[(2,2)]]:
            with self.assertRaises(ValueError):
                retain([1]*6,[1]*6,.6,edges)
        with self.assertRaises(ValueError):
            retain([1]*6,[np.nan]*6,.6,[])
        with self.assertRaises(ValueError):
            retain([1]*6,[1]*6,2.,[])

    def test_field_and_replay(self):
        x,y,d = spacing_field()
        for sign in (-1,1):
            self.assertTrue((np.diff(x+sign*d,axis=1)>0).all())
        self.assertLess(d[238,195]*d[365,195],0.)
        rng = np.random.default_rng(1122)
        a = rng.integers(0,256,(512,512,3),dtype=np.uint8)
        obs = observe(a)
        base = np.stack([project(obs,np.roll(a,j,axis=1))for j in range(4)])
        z = extend(obs,base)
        self.assertEqual(len(z),10)
        np.testing.assert_array_equal(z[0],base[0])
        np.testing.assert_array_equal(z[1],base[2])
        for q in z:
            np.testing.assert_array_equal(observe(q),obs)
        with self.assertRaises(ValueError):
            extend(obs^1,base)

    def test_switch(self):
        scores = [2,1,4,3,1,5,2,2,1,2]
        edges = [(2,3),(2,4),(2,5),(3,6),(6,7)]
        self.assertEqual(contrast_pair(scores,[1]*10,.6,edges,[0]),[2,5])
        self.assertEqual(contrast_pair(scores,[1]*10,.6,edges+[(0,2)],[0,2]),[6,7])
        self.assertEqual(contrast_pair(scores,[1]*10,.6,[(2,4),(3,6)],[0]),[])
        self.assertEqual(contrast_pair(scores,[1]*5+[.1]*5,.6,[(2,5)],[0]),[])
        with self.assertRaises(ValueError):
            contrast_pair(scores,[1]*10,.6,edges,[])

    def test_notch_is_selective(self):
        from portrait_display_probes_1115 import periodicity
        y,x = np.indices((512,512))
        pic = np.repeat((128+25*np.cos(x*np.pi/2))[...,None],3,axis=2).astype('uint8')
        obs = observe(pic)
        fixed = suppress_peaks(obs,pic)
        self.assertLess(periodicity(fixed),periodicity(pic))
        np.testing.assert_array_equal(observe(fixed),obs)
        plain = np.full_like(pic,120)
        np.testing.assert_array_equal(suppress_peaks(observe(plain),plain),plain)
        with self.assertRaises(ValueError):
            suppress_peaks(obs^1,pic)