import unittest
import numpy as np
from portrait_joint_capture_1111 import prefer_pair, trajectory_rank, decompose, select, replay_cost, cross_pairs, asymmetric


class JointCapture(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512,512,3),100,'uint8')
        self.pair = np.stack([self.raw-20,self.raw+20])
        self.valid = np.ones((512,512),'f')

    def test_conservation(self):
        np.testing.assert_array_equal(decompose(self.raw,self.pair,self.valid),self.pair)
        changed = decompose(self.raw+10,self.pair,self.valid)
        np.testing.assert_array_equal(changed,self.pair+7)
        np.testing.assert_array_equal(decompose(self.raw+10,self.pair,self.valid*0),self.pair)

    def test_replay(self):
        a,b = np.random.default_rng(1111).integers(0,61,self.pair.shape,'uint8')*4
        raw = a//4+3*(b//4)
        error,w = replay_cost(raw,a,b)
        self.assertAlmostEqual(w,.25,places=4)
        self.assertLess(error,.0001)
        self.assertAlmostEqual(replay_cost(raw,b,a)[1],.75,places=4)

    def test_source(self):
        rows = [dict(detector=.9,clear=True,train=.96,eye=.97)for _ in range(16)]
        b = dict(rows=rows,links=[(0,4),(0,5)])
        self.assertEqual(select(b,0),[0,5])
        rows[5]['eye'] = .8
        self.assertEqual(select(b,0),[0])

    def test_reject(self):
        with self.assertRaises(ValueError):
            decompose(self.raw,self.pair,self.valid*np.nan)
        with self.assertRaises(ValueError):
            cross_pairs(self.raw,[],[])
        with self.assertRaises(ValueError):
            asymmetric(self.raw,self.pair,self.valid,None,np.zeros(5))

    def test_stationary_tie(self):
        center = np.stack([self.raw]*4)
        rows = [[.5,.4,5,8],[.25,.5,6,7]]
        ranked,gains = trajectory_rank(self.raw,center,self.valid,rows)
        self.assertEqual(gains,[0.,0.])
        self.assertEqual(ranked,rows[::-1])

    def test_pair_fallback(self):
        self.assertTrue(prefer_pair(False,[.2,.1],1,2))
        self.assertFalse(prefer_pair(True,[.2,.1],1,2))
        self.assertFalse(prefer_pair(False,[.2,.2],1,2))
        self.assertFalse(prefer_pair(False,[.2,.1],2,1))
        with self.assertRaises(ValueError):
            prefer_pair(False,[.2,np.nan],1,2)