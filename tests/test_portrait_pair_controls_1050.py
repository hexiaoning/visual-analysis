import unittest

import numpy as np

from portrait_pair_controls_1050 import (
    alternatives, endpoints, fit, mixture, moments, ordered, propose_motion,
)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.img = np.full((512,512,3),117,'uint8')
        self.frames = np.full((5,512,512),117,'uint8')
        self.valid = np.ones((512,512),'f')

    def test_static(self):
        weights = fit([(self.frames,self.valid)])
        self.assertEqual(weights.shape,(264,3))
        self.assertTrue((endpoints(self.img,weights)==117).all())
        zero = np.zeros((264,6),'f')
        a = alternatives(self.img,np.stack([self.img]*6),zero)
        self.assertEqual(a.shape,(12,512,512,3))
        self.assertTrue((a==117).all())

    def test_temporal_order(self):
        x = np.random.default_rng(1050).integers(0,256,(5,512,512),dtype='uint8')
        y = x[[0,4,3,2,1]]
        np.testing.assert_allclose(ordered(x,self.valid),ordered(y,self.valid))

    def test_mixture_recovers_opposite_directions(self):
        h = np.zeros((4,265,265))
        for i, k in enumerate([0,0,1,1]):
            h[i,:2,:2] = np.eye(2)
            h[i,k,-1] = h[i,-1,k] = (-1)**i
            h[i,-1,-1] = 1.
        w = mixture(h,2)
        np.testing.assert_array_equal(np.abs(w).argmax(0), [0,1])
        self.assertTrue((np.abs(w).max(0)>.8).all())

    def test_invalid(self):
        with self.assertRaises(ValueError):
            mixture([],1)
        with self.assertRaises(ValueError):
            moments(self.frames,self.valid*0,0)
        with self.assertRaises(ValueError):
            propose_motion(self.img,np.full((264,1),np.nan))
        with self.assertRaises(ValueError):
            fit([])

    def test_disjoint_matches(self):
        from portrait_pair_controls_1050 import represented
        self.assertEqual(represented([(0,1)],[[0],[0,1]],[0]),[])
        self.assertEqual(represented([(0,1)],[[0],[0,1]],[0,1]),[(0,1)])

    def test_distinct_representatives(self):
        from portrait_pair_controls_1050 import representatives
        row = dict(clear=True, detector=.8, eye=.9, train=.9)
        rec = dict(rows=[row,row,dict(row,eye=.7)],links=[[0,2],[1,2]])
        self.assertEqual(representatives(rec),[0,2])
        rec['links'].append([0,0])
        with self.assertRaises(ValueError):
            representatives(rec)