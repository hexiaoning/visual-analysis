import unittest
import numpy as np
from portrait_light_pairs_1174 import camera_for,light,correct,select,consensus


class LightPairs(unittest.TestCase):
    def test_replay(self):
        for n in (32,64):
            obs = np.random.default_rng(n).integers(30,225,size=(n,n,3),dtype='u1')
            cam = camera_for(obs)
            pool = []
            for side in (-1,1):
                raw,offset = light(obs,side)
                self.assertTrue(np.isfinite(offset).all())
                z = correct(obs,raw,side)
                self.assertTrue(cam.contains(obs,z))
                pool.append(z)
            pool.append(pool[0])
            self.assertTrue(cam.contains(obs,consensus(obs,pool)))
            self.assertEqual(select(obs,pool,[1,1,1],np.eye(3)),[0])

    def test_neutral(self):
        obs = np.full((32,32,3),132,'u1')
        raw,_ = light(obs,1)
        pool = [raw]*3
        np.testing.assert_array_equal(consensus(obs,pool),raw)
        feat = np.ones((3,1))
        self.assertEqual(select(obs,pool,[1]*3,feat),[0])
        self.assertEqual(select(obs,pool,[0]*3,feat),[])
        with self.assertRaises(ValueError):
            select(obs,pool,[1,np.nan,1],feat)
        with self.assertRaises(ValueError):
            consensus(obs,[raw,raw,255-raw])
        with self.assertRaises(ValueError):
            light(obs,0)

    def test_single_input(self):
        from portrait_light_pairs_1174 import reconstruct,match_texture
        for n in (64,32):
            obs = np.random.default_rng(n).integers(50,210,size=(n,n,3),dtype='u1')
            h = 512//n
            model = (np.zeros((1,25),'f'),np.zeros((1,25,h*h),'f'))
            seen = []
            def decode(raw):
                seen.append(raw.shape)
                return raw
            pair = reconstruct(obs,decode,model)
            self.assertTrue(camera_for(obs).contains(obs,match_texture(obs,*pair)))
            self.assertEqual(len(seen),4 if n==64 else 3)
            self.assertTrue(all(camera_for(obs).contains(obs,p) for p in pair))