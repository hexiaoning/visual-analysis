import unittest
import numpy as np

from portrait_grid_motion_1063 import recover, demodulate
from portrait_local_shutter_1062 import hypotheses
from portrait_equal_exposure import expose


class GridMotionTest(unittest.TestCase):
    def test_unchanged(self):
        x = np.full((512,512,3),125,np.uint8)
        y,a,peaks,_ = recover(x)
        self.assertEqual(peaks,[])
        self.assertEqual(len(a),1)
        np.testing.assert_array_equal(y,x)

    def test_grid(self):
        v,u = np.indices((512,512))
        y = 120 + 20*np.cos(1.25*u+.09*v)+18*np.cos(1.33*v-.07*u)
        x = np.repeat(y[...,None].astype('uint8'),3,axis=-1)
        clean,peaks = demodulate(x)
        self.assertEqual(len(peaks),2)
        self.assertLess(clean[40:-40,40:-40].std(),x.std()*.15)

    def test_motion(self):
        x = np.random.default_rng(43).integers(65,170,(512,512,3),dtype=np.uint8)
        z = expose(x,np.roll(x,15,axis=1))
        v,u = np.indices((512,512))
        grid = 1+.15*np.cos(1.5*u-.035*v)
        raw = np.rint(z*grid[...,None]).astype('uint8')
        clean,a,peaks,_ = recover(raw)
        self.assertEqual(len(a),4)
        for p,q in zip(a,a[::-1]):
            np.testing.assert_array_equal(expose(p,q),clean)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            demodulate(np.zeros((64,64,3),np.uint8))
        with self.assertRaises(ValueError):
            hypotheses(np.zeros((512,512,3),np.uint8),motion_sigma=np.nan)