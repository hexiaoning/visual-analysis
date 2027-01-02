import unittest
import numpy as np
from portrait_slice_1180 import lags,recover


class SliceTests(unittest.TestCase):
    def test_repeated_texture(self):
        base = np.random.default_rng(1180).normal(100,25,(256,256)).astype('f')
        for step in [(11,-4),(15,1),(0,13)]:
            raw = np.mean([np.roll(base,(k*step[1],k*step[0]),(0,1))
                           for k in range(-3,4)],axis=0)
            fit = np.array(lags(raw)[0])
            self.assertLess(min(np.linalg.norm(fit-step),np.linalg.norm(fit+step)),.51)

    def test_constant(self):
        raw = np.full((512,512,3),91,np.uint8)
        z,_ = recover(raw)
        np.testing.assert_array_equal(z,np.stack([raw]*4))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            lags(np.full((256,256),np.nan))
        with self.assertRaises(ValueError):
            recover(np.zeros((512,512,3),'f'))