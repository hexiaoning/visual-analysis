import unittest
import numpy as np
from portrait_directional_novelty_1120 import (
    candidates, contours, separation, radius, coherence, guarded, independent, consensus, observe, REGIONS,
)


class DirectionalTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512,512,3),100,np.uint8)
        for u,v in REGIONS:
            self.pic[v-12:v+12,u-22:u+22] = 200

    def test_changes(self):
        a = contours(self.pic)
        self.assertEqual(separation(a,a),0.)
        self.assertLess(separation(a,contours(self.pic//2)),radius(self.pic))
        other = self.pic.copy()
        for n,(u,v) in enumerate(REGIONS[:2]):
            other[v-12:v+12,u-22:u+22] = 100
            other[v-12:v+12,u-12:u+32] = 200
            delta = separation(a,contours(other))
            if n == 0:
                self.assertEqual(delta,0.)
            else:
                self.assertGreater(delta,radius(self.pic))
        with self.assertRaises(ValueError):
            separation(a,a*np.nan)

    def test_projection(self):
        rng = np.random.default_rng(9)
        bank = rng.integers(0,256,(5,512,512,3),dtype=np.uint8)
        obs = observe(bank[0])
        views = candidates(obs,bank)
        self.assertEqual(len(views),8)
        mixed = consensus(obs,bank)
        self.assertEqual(len(mixed),4)
        for q in [*views,*mixed]:
            np.testing.assert_array_equal(observe(q),obs)
        self.assertEqual(len(candidates(bank[0],bank)),4)
        with self.assertRaises(ValueError):
            candidates(obs ^ 1,bank)

    def test_guard(self):
        blank = np.zeros_like(self.pic)
        self.assertGreater(coherence(self.pic),.4)
        frames = [self.pic,blank,self.pic]
        r = dict(scores=[1.,2.,None],directional=[[0,1],[0,2]])
        self.assertEqual(guarded(r,frames,.4)['ids'],[0])
        self.assertEqual(guarded(r,frames,1.)['ids'],[])
        with self.assertRaises(ValueError):
            guarded(r,frames,float('nan'))

    def test_rewarped_donors(self):
        r = dict(scores=[1.,2.,3.],directional=[[0,1],[0,2],[1,2]])
        self.assertEqual(independent(r,[.8]*3,.5,[0,0,1]),[1,2])
        self.assertEqual(independent(r,[.8,.4,.3],.5,[0,0,1]),[0])
        with self.assertRaises(ValueError):
            independent(r,[.8,.4,.3],.5,[0,0])