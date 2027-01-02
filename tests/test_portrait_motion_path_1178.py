import unittest
import numpy as np
from portrait_motion_path_1178 import operators,solve,TIME


class ExposurePath(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((33,51),dtype='f')
        self.maps = np.stack([np.stack([x+4*t,y-2*t],-1) for t in TIME])
        self.raw = np.random.default_rng(178).normal(100,30,x.shape).astype('f')

    def test_integration(self):
        a,b = operators(self.maps)
        one = np.ones(self.raw.size,'f')
        np.testing.assert_allclose(a@one,1.,atol=2.e-7)
        np.testing.assert_allclose(b@one,0.,atol=1.e-7)
        x = np.broadcast_to(np.arange(51,dtype='f'),self.raw.shape)
        slope = (b@x.ravel()).reshape(x.shape)
        np.testing.assert_allclose(slope[:,5:-5],4*np.mean(TIME**2),atol=3.e-6)

    def test_reversal(self):
        mid,drift,error = solve(self.raw,self.maps,1.)
        a,b,c = solve(self.raw,self.maps[::-1],1.)
        np.testing.assert_allclose(mid,a,atol=.01)
        np.testing.assert_allclose(drift,-b,atol=.01)
        self.assertAlmostEqual(error,c,places=3)
        self.assertGreater(np.linalg.norm(drift),1.)
        self.assertLess(error,solve(self.raw,self.maps,0.)[-1])

    def test_dc(self):
        x = np.full_like(self.raw,73)
        y,z,_ = solve(x,self.maps,1.)
        np.testing.assert_allclose(x,y,atol=.001)
        np.testing.assert_allclose(z,0.,atol=.001)
        with self.assertRaises(ValueError):
            solve(x,self.maps,-1.)
        with self.assertRaises(ValueError):
            operators(self.maps[:6])

    def test_pair_route(self):
        from portrait_motion_path_1178 import emphasize,use_endpoints
        for ids in ([],[1],[0,2],[1,2],[3,0]):
            self.assertFalse(use_endpoints(ids))
        for ids in ([1,0],[2,3]):
            self.assertTrue(use_endpoints(ids))
        with self.assertRaises(ValueError):
            use_endpoints([1,1])
        pool = np.full((12,512,512,3),120,'u1')
        pool[3,210:240,180:220] = 160
        pair = emphasize(pool)
        pool[[3,5]] = pool[[5,3]]
        np.testing.assert_array_equal(pair[[1,0,2,3]],emphasize(pool))