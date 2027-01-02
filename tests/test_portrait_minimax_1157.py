import unittest
from itertools import combinations
import numpy as np
from portrait_minimax_1157 import minimize, distances, groups
from portrait_patch_posterior_1142 import patches,disagreement


class SelectionTests(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(8)
        for _ in range(8):
            t = rng.random((7,7,3))
            t = (t+t.transpose(1,0,2))/2
            t[np.arange(7),np.arange(7)] = 0
            valid = [0,2,3,4,5,6]
            rows = []
            for size in range(1,5):
                for ids in combinations(valid,size):
                    if 0 not in ids or any(np.median(t[a,b])<=.30 for a,b in combinations(ids,2)):
                        continue
                    cost = [min(max(t[a,b]) for a in ids) for b in valid]
                    rows.append((max(cost),np.mean(cost),size,ids))
            self.assertEqual(minimize(t,valid,4,0),list(min(rows)[3]))

    def test_joint(self):
        t = np.zeros((3,3,3))
        t[0,1] = t[1,0] = [.8,.9,.8]
        t[0,2] = t[2,0] = [.1,.1,.7]
        t[1,2] = t[2,1] = [.6,.1,.1]
        self.assertEqual(minimize(t,[0,1,2],1),[2])
        self.assertEqual(minimize(t,[0,1,2],2,0),[0,1])

    def test_regions(self):
        bank = np.random.default_rng(42).integers(0,256,(3,512,512,3),dtype=np.uint8)
        t = distances(bank)
        for a,b in combinations(range(3),2):
            self.assertAlmostEqual(np.median(t[a,b]),disagreement(patches(bank[a]),patches(bank[b])))

    def test_invalid(self):
        t = np.zeros((2,2,3))
        self.assertEqual(minimize(t,[],1),[])
        self.assertEqual(minimize(t,[0,1],2),[0])
        with self.assertRaises(ValueError):
            minimize(t,[0],2,1)
        t[0,1] = np.nan
        with self.assertRaises(ValueError):
            minimize(t,[0,1],2)

    def test_groups(self):
        t = np.zeros((5,5,3))
        t[2,0] = [.3,.3,.3]
        t[2,1] = [.2,.4,.1]
        t[3,0] = [.6,.7,.8]
        t[3,1] = [.5,.5,.5]
        self.assertEqual(groups(t,[0,1,2,3],[0,1]),{0:[2],1:[3]})
        self.assertEqual(groups(t,[],[]),{})
        with self.assertRaises(ValueError):
            groups(t,[1,2],[])