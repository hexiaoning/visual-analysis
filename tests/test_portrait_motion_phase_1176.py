import unittest
import numpy as np
from portrait_motion_phase_1176 import response,recover,guided


class Shutter(unittest.TestCase):
    def test_reverse_timing(self):
        left = response((17,-4),128,.7)
        right = response((17,-4),128,-.7)
        np.testing.assert_allclose(left.conj(),right,atol=1e-12)
        self.assertAlmostEqual(left[0,0],1)
        self.assertGreater(abs(left.imag).max(),.2)
        self.assertLess(abs(response((17,-4),128,0.).imag).max(),1e-12)

    def test_static(self):
        raw = np.full((512,512,3),83,'u1')
        z,m = recover(raw,np.ones(raw.shape[:2]),np.zeros((3,3)))
        self.assertEqual(len(m),49)
        self.assertEqual(z.shape,(6,*raw.shape))
        self.assertTrue((guided(z,z[:2])==83).all())

    def test_validation(self):
        with self.assertRaises(ValueError):
            response((1,np.nan),128,0.)
        with self.assertRaises(ValueError):
            response((81,0),128,.3)
        with self.assertRaises(ValueError):
            guided(np.zeros((6,512,512,3),'u1'),np.ones((1,512,512,3),'u1'))

    def test_grid(self):
        from portrait_motion_phase_1176 import screen_score,repeated_peak
        y,x = np.indices((512,512))
        for mask in [1.,(abs(x-192)<32)&(abs(y-230)<30)]:
            z = np.rint(128+14*np.sin(2*np.pi*(.25*x+.05*y))*mask)
            pic = np.repeat(z[...,None],3,axis=2).astype('u1')
            self.assertGreater(screen_score(pic),.05)
        self.assertLess(repeated_peak(pic),.05)
        self.assertLess(screen_score(np.full_like(pic,128)),.05)