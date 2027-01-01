import unittest
import numpy as np
from portrait_set_render_1053 import render,decode_pair,shared_band
from portrait_set_difference_1053 import differences
from portrait_feature_fidelity_1051 import camera_for


class RenderTests(unittest.TestCase):
    def test_constraints(self):
        rng=np.random.default_rng(53)
        obs=rng.integers(60,180,(64,64,3),dtype='uint8')
        lum=rng.normal(120,20,(4,512,512)).astype('f')
        cam=camera_for(obs)
        views,pair=decode_pair(obs,lum,lambda x:x)
        self.assertTrue(all(cam.contains(obs,x) for x in shared_band(obs,lum,views)))
        self.assertLess(pair[0],pair[1])
        self.assertTrue(all(cam.contains(obs,x)for x in views))
        with self.assertRaises(ValueError):
            render(obs,lum[:3])

    def test_pair_symmetry(self):
        rng=np.random.default_rng(53)
        a,b=rng.integers(0,256,(2,512,512,3),dtype='uint8')
        def score(bank):
            return differences([a,b],bank,[(0,1)])[0]['rows'][0]['score']
        self.assertAlmostEqual(score([b,a]),1.)
        self.assertEqual(score([b,b]),0.)
        with self.assertRaises(ValueError):
            differences([a,a],[a,b],[(0,1)])