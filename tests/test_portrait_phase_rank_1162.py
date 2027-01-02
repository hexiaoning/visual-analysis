import unittest
import numpy as np
from portrait_phase_rank_1162 import alternatives, fit, predict, render, training_pair
from portrait_phase_cover_1161 import PhaseFamily, camera_for


class RankTest(unittest.TestCase):
    def setUp(self):
        pic = np.random.default_rng(31).integers(0,256,(512,512,3),dtype='u1')
        obs = camera_for(np.zeros((32,32,3),'u1')).forward(pic)
        self.f = PhaseFamily(obs,pic)

    def test_fit(self):
        x,y = training_pair(self.f,self.f.pic,5)
        np.testing.assert_allclose(x.mean(1),0,atol=1e-6)
        w = fit([(x,y)])
        self.assertGreater(np.sum((x@w)*y),0)
        codes = alternatives(self.f,np.stack([w,w]),5)
        self.assertEqual(codes[0].tolist(),predict(self.f,w,5))
        np.testing.assert_array_equal(codes[0],codes[1])

    def test_batch(self):
        codes = np.array([[2,4,6],[0,6,2]])
        for pic,code in zip(render(self.f,codes),codes):
            self.assertTrue(self.f.cam.contains(self.f.obs,pic))
            np.testing.assert_array_equal(pic,self.f.decode(code))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit([])
        with self.assertRaises(ValueError):
            render(self.f,np.array([[-1]]))
        with self.assertRaises(ValueError):
            predict(self.f,np.zeros(1))