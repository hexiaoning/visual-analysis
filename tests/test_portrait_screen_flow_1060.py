import unittest
import numpy as np

from portrait_screen_flow_1060 import descreen, stable_subset, lift, probes


class ScreenTest(unittest.TestCase):
    def test_preserve_constant(self):
        pic = np.full((512,512,3),60,np.uint8)
        np.testing.assert_array_equal(descreen(pic),pic)
        self.assertGreater(lift(pic).mean(),pic.mean())
        self.assertEqual(len(list(probes(pic))),3)

    def test_spectral_peak(self):
        pic = np.full((512,512,3),100,np.uint8)
        pic[::4] = 200
        self.assertLess(descreen(pic).std(),pic.std()/2)

    def test_stability(self):
        row = dict(clear=True,detector=.6,eye=.8,train=.7)
        m = dict(rows=[row]*4,links=[(0,1),(1,2),(0,2)])
        v = np.array([[1.,0],[1.,0],[0,1],[0,1]])
        ids,s = stable_subset(m,v,['a','a','b','c'])
        self.assertEqual(ids,[0,1])
        self.assertEqual(s,[1,1,-1,-1])
        with self.assertRaises(ValueError):
            stable_subset(m,v[:2],['a','a'])

    def test_reject_wrong_crop(self):
        with self.assertRaises(ValueError):
            descreen(np.zeros((64,64,3),np.uint8))

    def test_keep_anchor_and_reject_clipped(self):
        from portrait_screen_flow_1060 import anchored
        row = dict(clear=True,detector=.6,eye=.8,train=.7)
        m = dict(rows=[row]*4,links=[(0,1),(1,2),(0,2)])
        images = np.full((4,512,512,3),120,np.uint8)
        images[1] = 0
        self.assertEqual(anchored(m,[.9]*4,images),[0,2])
        self.assertEqual(anchored(m,[.1]*4,images),[])