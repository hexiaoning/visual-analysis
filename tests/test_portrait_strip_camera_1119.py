import unittest
import numpy as np
from portrait_strip_camera_1119 import observe, project, restore, hypotheses


class CameraTests(unittest.TestCase):
    def test_rounding_and_orientation(self):
        a = np.zeros((512,512,3),'uint8')
        a[4,16] = [31,32,33]
        o = observe(a)
        self.assertEqual(o[1,1].tolist(),[0,1,1])
        self.assertEqual(o.sum(),2)

    def test_projection(self):
        rng = np.random.default_rng(19)
        o = rng.integers(0,256,(128,32,3),dtype=np.uint8)
        o[::2] = [0,255,128]
        x = rng.normal(120,180,(512,512,3))
        np.testing.assert_array_equal(observe(project(o,x)),o)
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            project(o,x)
        with self.assertRaises(ValueError):
            observe(o)

    def test_replay(self):
        rng = np.random.default_rng(119)
        a = rng.integers(0,256,(512,512,3),dtype=np.uint8)
        o = observe(a)
        z = restore(o,np.full((5,512,512),128.))
        self.assertEqual(len(z),6)
        bank = hypotheses(o,z[1],np.stack([a,a[:,::-1]]))
        self.assertEqual(len(bank),10)
        for q in [*z,*bank]:
            np.testing.assert_array_equal(observe(q),o)
        with self.assertRaises(ValueError):
            restore(o,np.zeros((4,512,512)))