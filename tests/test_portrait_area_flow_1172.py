import unittest
import numpy as np
from portrait_area_flow_1172 import field, maps, distortion, sources
from portrait_feature_fidelity_1051 import camera_for


class AreaFlow(unittest.TestCase):
    def test_divergence(self):
        for angle in np.arange(8)*np.pi/4:
            f = field(angle)
            div = np.gradient(f[:,:,0],axis=1)+np.gradient(f[:,:,1],axis=0)
            self.assertLess(abs(div).max(),1e-5)

    def test_distortion(self):
        fields = maps()
        self.assertEqual(len(fields),8)
        for coords in fields:
            lo,hi,stretch = distortion(coords)
            self.assertGreater(lo,.97)
            self.assertLess(hi,1.03)
            self.assertLess(stretch,2.5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            field(np.nan)
        coords = maps()[0]
        coords[:,:,0] *= -1
        with self.assertRaises(ValueError):
            distortion(coords)

    def test_replay(self):
        pic = np.random.default_rng(1172).integers(256,size=(512,512,3),dtype='u1')
        for n in [32,64]:
            cam = camera_for(np.zeros((n,n,3),'u1'))
            obs = cam.forward(pic)
            pool = sources(obs,pic)
            np.testing.assert_array_equal(pool[0],pic)
            for x in pool[1:]:
                self.assertTrue(cam.contains(obs,x))
                self.assertFalse(np.array_equal(pic,x))