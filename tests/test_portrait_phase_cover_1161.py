import unittest
import numpy as np
from portrait_phase_cover_1161 import PhaseFamily, SHIFTS, camera_for


class PhaseCover(unittest.TestCase):
    def setUp(self):
        self.pic = np.random.default_rng(31).integers(0,256,(512,512,3),dtype='u1')
        self.cam = camera_for(np.zeros((32,32,3),'u1'))
        self.obs = self.cam.forward(self.pic)
        self.f = PhaseFamily(self.obs,self.pic)

    def test_replay(self):
        out = self.f.decode([0,4,7,4,0,7])
        self.assertTrue(self.cam.contains(self.obs,out))
        self.assertFalse(np.array_equal(self.pic,out))
        self.assertTrue(np.array_equal(self.pic,self.f.decode([])))

    def test_tile_lock(self):
        out = self.f.decode([3])
        change = np.any(out != self.pic, axis=-1)
        y,x = divmod(int(self.f.order[0]),32)
        change[16*y:16*y+16,16*x:16*x+16] = False
        self.assertFalse(change.any())

    def test_consensus(self):
        self.assertEqual(self.f.consensus(self.pic[None]),[0]*32)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.f.decode([len(SHIFTS)])
        with self.assertRaises(ValueError):
            PhaseFamily(np.zeros_like(self.obs),self.pic)