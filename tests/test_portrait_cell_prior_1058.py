import unittest
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_cell_prior_1058 import fit, design, candidates, sharpened


class CellPriorTest(unittest.TestCase):
    def test_replay(self):
        pic = np.random.default_rng(1).integers(0, 256, (512,512,3), dtype=np.uint8)
        cam = BlockMeanCamera(32)
        obs = cam.forward(pic)
        w = fit([pic], 16)
        group = list(candidates(obs,pic,w))
        self.assertEqual(len(group),3)
        np.testing.assert_array_equal(group[0],pic)
        for x in group + list(sharpened(obs,group[-1])):
            self.assertTrue(cam.contains(obs,x))

    def test_flat(self):
        pic = np.full((512,512,3), 85, np.uint8)
        obs = pic[::8,::8]
        w = fit([pic],64)
        for x in candidates(obs,pic,w):
            np.testing.assert_array_equal(x,pic)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            design(np.zeros((64,64,3)))
        with self.assertRaises(ValueError):
            fit([],32)
        with self.assertRaises(ValueError):
            list(sharpened(np.zeros((32,32,3),np.uint8),np.ones((512,512,3),np.uint8)))