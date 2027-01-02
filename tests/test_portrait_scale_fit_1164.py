import unittest
import numpy as np
from portrait_scale_fit_1164 import generate, camera_for


class MultiScaleFit(unittest.TestCase):
    def test_resolutions(self):
        rng = np.random.default_rng(29)
        library = rng.integers(256,size=(3,320,384),dtype='u1')
        prior = rng.integers(256,size=(512,512,3),dtype='u1')
        for n in (32,64):
            cam = camera_for(np.zeros((n,n,3),'u1'))
            obs = cam.forward(prior)
            z,order = generate(obs,prior,library,3)
            self.assertEqual(len(z),7)
            np.testing.assert_array_equal(z[0],prior)
            np.testing.assert_array_equal(np.sort(order,axis=0),np.tile(np.arange(3)[:,None],(1,3)))
            self.assertTrue(all(cam.contains(obs,x) for x in z))
            for j,k in enumerate(order[:,0]):
                np.testing.assert_array_equal(z[j+4,192:272,128:256],z[k+1,192:272,128:256])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            generate(np.zeros((48,48,3),'u1'),None,None)

    def test_representative(self):
        from portrait_scale_fit_1164 import representative
        x = np.full((512,512,3),125,'u1')
        y = x.copy()
        y[:,::6] = 0
        self.assertEqual(representative([y,x,x],[1,1,1],[1,.9,.8]),1)
        self.assertIsNone(representative([x],[0],[1]))