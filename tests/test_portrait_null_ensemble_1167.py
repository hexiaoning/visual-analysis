import unittest
import numpy as np
from portrait_null_ensemble_1167 import alternatives, camera_for, prototypes


class NullEnsemble(unittest.TestCase):
    def test_modes(self):
        x = np.random.default_rng(31).integers(256,size=(4,320,384),dtype='u1')
        bank = np.repeat(x,2,axis=0)
        ids = prototypes(bank,4)
        self.assertEqual(len(set(j//2 for j in ids)),4)
        self.assertEqual(ids,prototypes(bank,4))

    def test_constant(self):
        bank = np.zeros((6,320,384),'u1')
        self.assertEqual(len(set(prototypes(bank,4))),4)

    def test_replay(self):
        pic = np.full((512,512,3),128,'u1')
        bank = np.random.default_rng(1).integers(256,size=(2,320,384),dtype='u1')
        for n in [32,64]:
            obs = np.full((n,n,3),128,'u1')
            a,b = alternatives(obs,pic,bank)
            self.assertTrue(camera_for(obs).contains(obs,a))
            self.assertTrue(camera_for(obs).contains(obs,b))
            self.assertFalse(np.array_equal(a,b))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            prototypes(np.zeros((2,320,384),'u1'),3)