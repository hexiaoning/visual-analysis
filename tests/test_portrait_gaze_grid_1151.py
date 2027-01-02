import unittest
from unittest.mock import patch
import numpy as np
from portrait_gaze_grid_1151 import generate, shortlist, representatives
from portrait_preimage import BlockMeanCamera


class GridTests(unittest.TestCase):
    def setUp(self):
        self.obs = np.full((32,32,3),128,np.uint8)
        self.seeds = np.full((3,512,512,3),128,np.uint8)
        self.seeds[1,360:372,200:320] = 30
        self.seeds[2,370:392,200:320] = 222

    def test_independent(self):
        anchors = [(1,x,236,0,1) for x in (193,319)]
        with patch('portrait_gaze_grid_1151.fit',return_value=[(1,None,anchors)]):
            z,_ = generate(self.obs,self.seeds,lambda x:x)
        self.assertEqual(z.shape,(15,512,512,3))
        self.assertTrue(all(BlockMeanCamera(16).contains(self.obs,x) for x in z))
        for i,x in enumerate(z):
            np.testing.assert_array_equal(x[:304],z[i//3*3,:304])
            np.testing.assert_array_equal(x[304:],z[i%3,304:])
        ids = representatives(self.obs,z,[1]*15,[1]*15)
        self.assertIn(0,ids)
        self.assertEqual(len(ids),len(set(i//3 for i in ids)))
        self.assertFalse(np.array_equal(z[9],z[12]))
        self.assertFalse(np.array_equal(z[1],z[2]))

    def test_no_anchor(self):
        with patch('portrait_gaze_grid_1151.fit',return_value=[]):
            with self.assertRaises(ValueError):
                generate(self.obs,self.seeds,lambda x:x)

    def test_shortlist(self):
        z = [self.seeds[0]]*3
        self.assertEqual(shortlist(self.obs,z,[1,1,1],[1,.9,.9]),[0])
        self.assertEqual(shortlist(self.obs,z,[0,1,-1],[1,.77,.9]),[])
        with self.assertRaises(ValueError):
            shortlist(self.obs,z,[1,1,1],[1,.9,np.nan])

    def test_replay(self):
        with self.assertRaises(ValueError):
            shortlist(self.obs,self.seeds,[1,1,1],[1,.9,.9])