import unittest
import numpy as np
from portrait_pair_cover_1160 import cover, decode, regional_losses
from portrait_patch_posterior_1142 import patches, disagreement
from portrait_feature_fidelity_1051 import camera_for


class PairCover(unittest.TestCase):
    def test_pairs(self):
        for n in range(1, 32):
            rows = cover(n)
            self.assertEqual(len(rows), n*n)
            for j in range(3):
                self.assertEqual(len({(r[j],r[j-1]) for r in rows}), n*n)
            if n != 2:
                self.assertEqual(rows[:n], [(j,j,j) for j in range(n)])

    def test_median(self):
        rng = np.random.default_rng(5)
        for n in (2,5,30):
            for _ in range(10):
                losses = rng.random((n,3))
                best = np.median(losses[np.array(cover(n)),np.arange(3)], axis=1).min()
                self.assertEqual(best, np.median(losses.min(0)))

    def test_decode(self):
        obs = np.full((32,32,3), 128, 'u1')
        cam = camera_for(obs)
        rng = np.random.default_rng(24)
        bank = [cam.project_smooth(obs,rng.integers(256,size=(512,512,3),dtype='u1'))
                for _ in range(3)]
        table = regional_losses([patches(x) for x in bank],bank[1])
        for row in cover(3):
            x = decode(obs,bank,row)
            self.assertTrue(cam.contains(obs,x))
            self.assertAlmostEqual(disagreement(patches(x),patches(bank[1])),
                                   np.median(table[list(row),np.arange(3)]),places=6)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            cover(0)
        with self.assertRaises(ValueError):
            decode(None,[None],(-1,0,0))