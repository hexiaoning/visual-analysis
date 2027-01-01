import unittest
import numpy as np

from portrait_phase_align_1059 import align, shift_audit
from portrait_preimage import BlockMeanCamera
from portrait_pose_control_1012 import describe


class AlignTest(unittest.TestCase):
    def test_exact(self):
        pic = np.random.default_rng(1).integers(0,256,(512,512,3),dtype=np.uint8)
        for n in (8,16,32):
            cam = BlockMeanCamera(n)
            obs = cam.forward(pic)
            raw = np.roll(pic,3,axis=0)
            group = list(align(obs,raw))
            self.assertEqual(len(group),3)
            for x in group:
                self.assertTrue(cam.contains(obs,x))

    def test_flat(self):
        pic = np.full((512,512,3),125,np.uint8)
        for x in align(pic[::8,::8],pic):
            np.testing.assert_array_equal(pic,x)

    def test_shift(self):
        pic = np.random.default_rng(2).integers(0,256,(512,512,3),dtype=np.uint8)
        full = np.ones((512,512),'f')
        a = describe(pic,full)
        b = describe(np.roll(pic,2,axis=1),full)
        self.assertEqual(shift_audit(b,a,.9)['offsets'],[[2,0]]*4)
        self.assertFalse(shift_audit(b,a,.1)['shift_hit'])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            list(align(np.zeros((12,12,3)),np.zeros((512,512,3))))