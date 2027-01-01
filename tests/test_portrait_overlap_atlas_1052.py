import unittest
import numpy as np

from portrait_feature_fidelity_1051 import camera_for
from portrait_overlap_atlas_1052 import Atlas, features, guided, sharpen, coherent


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.train = np.random.default_rng(1052).integers(
            40,200,(3,512,512),dtype=np.uint8)

    def test_constant(self):
        atlas = Atlas(np.full_like(self.train,115),32)
        obs = np.full((32,32,3),115,'uint8')
        self.assertTrue((atlas.synthesize(obs,None)==115).all())

    def test_exact_replay(self):
        atlas = Atlas(self.train,64)
        obs = self.train[0,:64,:64,None].repeat(3,axis=2)
        a = atlas.synthesize(obs,np.zeros((192,64),'f'))
        pair = guided(obs,a,lambda x:x)
        for group in (a, pair, sharpen(obs,a), coherent(obs,pair)):
            for x in group:
                self.assertTrue(camera_for(obs).contains(obs,x))

    def test_descriptors_ignore_constant_offset(self):
        z = self.train[1,:32,:32]
        i = np.arange(5,25)
        x,c = features(z,i,i)
        y,d = features(z+10,i,i)
        np.testing.assert_allclose(x,y,atol=1.e-6)
        np.testing.assert_allclose(c,d,rtol=1.e-6)

    def test_reject(self):
        with self.assertRaises(ValueError):
            Atlas(self.train,48)
        with self.assertRaises(ValueError):
            Atlas(self.train[:0],32)
        with self.assertRaises(ValueError):
            guided(np.zeros((32,32,3),'uint8'),np.stack([self.train]*3,axis=-1),lambda x:x)

    def test_restore_uses_first_accepted_branch(self):
        from unittest.mock import patch
        from portrait_overlap_atlas_1052 import restore
        obs = np.full((64,64,3),120,'uint8')
        with patch('portrait_feature_fidelity_1051.exact_screen',return_value={'ids':[1]}):
            a,r = restore(obs,None,np.zeros((192,64),'f'),lambda x:x,None,None)
        self.assertEqual(r['branch'],'edge')
        self.assertTrue(camera_for(obs).contains(obs,a[1]))

    def test_restore_fallback(self):
        from unittest.mock import patch
        from portrait_overlap_atlas_1052 import restore
        atlas = Atlas(self.train,64)
        obs = np.full((64,64,3),120,'uint8')
        with patch('portrait_feature_fidelity_1051.exact_screen',
                   side_effect=[{'ids':[]},{'ids':[]},{'ids':[0]}]):
            a,r = restore(obs,atlas,np.zeros((192,64),'f'),lambda x:x,None,None)
        self.assertEqual(r['branch'],'guided')
        self.assertTrue(camera_for(obs).contains(obs,a[0]))