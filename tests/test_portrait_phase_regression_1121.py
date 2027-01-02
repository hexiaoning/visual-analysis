import unittest

import numpy as np
from portrait_phase_regression_1121 import (
    adapt, alternatives, estimate, features, fit_power, observe, render, train,
)


class PhaseRegression(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1121)
        self.pics = self.rng.integers(0,256,(5,512,512,3),dtype=np.uint8)

    def test_dc_and_count(self):
        model, count = train(self.pics[:2])
        self.assertEqual(count.sum(),8192)
        obs = np.full((128,32,3),85,np.uint8)
        x, g = features(obs)
        self.assertTrue(np.all(g==16))
        self.assertFalse(x.any())
        np.testing.assert_allclose(estimate(obs,model),85,atol=1.e-4)
        with self.assertRaises(ValueError):
            train([])

    def test_orientation(self):
        y,x = np.indices((128,32))
        for plane,major in [(x*6,0),(y*2,8)]:
            obs = np.repeat(plane[...,None],3,axis=2).astype('uint8')
            _,g = features(obs)
            self.assertTrue(np.all(g.reshape(128,32)[4:-4,4:-4]==major))

    def test_exact(self):
        model,_ = train(self.pics[1:3])
        weights = fit_power(self.pics[1:3])
        obs = observe(self.pics[0])
        views = render(obs,self.pics,model)
        enhanced = adapt(obs,views,weights)
        bank = alternatives(obs,enhanced)
        self.assertEqual(bank.shape,(6,512,512,3))
        np.testing.assert_array_equal(bank[:2],enhanced[[0,2]])
        self.assertFalse(np.array_equal(bank[2],bank[3]))
        with self.assertRaises(ValueError):
            alternatives(obs^1,enhanced)
        for q in [*views,*enhanced,*bank]:
            np.testing.assert_array_equal(observe(q),obs)
        with self.assertRaises(ValueError):
            render(obs^1,self.pics,model)
        with self.assertRaises(ValueError):
            adapt(obs^1,views,weights)
        with self.assertRaises(ValueError):
            estimate(obs,model*np.nan)
        with self.assertRaises(ValueError):
            adapt(obs,views,weights*np.nan)