import unittest
import numpy as np
from portrait_motion_posterior_1165 import Motion


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(25)
        self.prior = self.rng.integers(256,size=(512,512,3),dtype='u1')

    def test_adjoint(self):
        for n in [32,64]:
            m = Motion(np.full((n,n,3),128,'u1'),self.prior)
            z = self.rng.standard_normal((128,128,3),dtype='f')
            a = self.rng.standard_normal((n,n),dtype='f')
            np.testing.assert_allclose(np.sum(m.forward(z)*a),np.sum(z*m.adjoint(a)),
                                       atol=.002,rtol=1e-4)

    def test_residual(self):
        m = Motion(np.full((64,64,3),128,'u1'),self.prior)
        e = m.residual-m.forward(m.solve(m.residual))
        self.assertLess(np.linalg.norm(e),np.linalg.norm(m.residual))

    def test_replay(self):
        m = Motion(np.full((32,32,3),128,'u1'),self.prior)
        pics = list(m.variants(1))
        self.assertEqual(len(pics),4)
        self.assertTrue(all(m.cam.contains(m.obs,x) for x in pics))
        self.assertFalse(np.array_equal(pics[2],pics[3]))

    def test_zero(self):
        m = Motion(np.full((64,64,3),128,'u1'),np.full_like(self.prior,128))
        self.assertFalse(m.solve(m.residual).any())
        with self.assertRaises(ValueError):
            list(m.variants(-1))

    def test_calibration(self):
        for n,j in [(32,0),(64,1)]:
            m = Motion(np.full((n,n,3),128,'u1'),self.prior)
            np.testing.assert_array_equal(m.calibrated(),list(m.corrections())[j])