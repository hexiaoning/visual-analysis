import unittest
import numpy as np
from portrait_spectrum_path_1113 import (
    locations, POINTS, spectra, prior, estimate, hypotheses, coherent, inverse,
    regularized, travel)


class SpectrumPath(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((448,448,3),110,'uint8')
        self.motion = np.tile([0.,9.],(4,1))

    def test_geometry(self):
        mat = np.array([[0.,2.,24.],[-2.,0.,640.]])
        p = locations(mat)
        np.testing.assert_allclose(p@mat[:,:2].T+mat[:,2],POINTS)
        with self.assertRaises(ValueError):
            locations(np.zeros((2,3)))

    def test_forward_model(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0,256,(448,448),'uint8')
        ref = prior(spectra(y,POINTS))
        f = np.fft.fftfreq(80)[:,None]
        p = np.stack([ref*(np.sinc(f*9)**2+.15)]*4)
        v = coherent(estimate(p,ref))
        self.assertTrue(np.allclose(v,self.motion,atol=.01))
        self.assertEqual(len(hypotheses()),361)

    def test_constant(self):
        for robust in (True,False):
            q = regularized(self.frame,POINTS,self.motion,robust=robust)
            np.testing.assert_array_equal(q,self.frame)
        np.testing.assert_array_equal(inverse(self.frame,POINTS,self.motion,.01),self.frame)

    def test_no_relative_motion(self):
        rng = np.random.default_rng(10)
        center = rng.integers(0,256,(512,512,3),'uint8')
        for q in travel(center,np.ones((512,512),'f'),np.eye(2,3),self.motion):
            np.testing.assert_array_equal(q,center)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            coherent(np.zeros((4,3)))
        with self.assertRaises(ValueError):
            inverse(self.frame,POINTS,self.motion,0.)