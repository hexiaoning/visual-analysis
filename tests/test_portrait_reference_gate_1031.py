import unittest
import numpy as np

from portrait_reference_gate_1031 import features, calibrate, resolved, select


class GateTest(unittest.TestCase):
    def test_calibration(self):
        a = np.ones((4, 9))
        b = np.zeros_like(a)
        model = calibrate(a, b)
        self.assertTrue(resolved(a[0], model))
        self.assertFalse(resolved(b[0], model))
        for bad in (a[:2], a, a*np.nan):
            with self.assertRaises(ValueError):
                calibrate(a, bad)

    def test_disjoint(self):
        r = dict(links=[[2, 1]], train=[1., .8, .9], eye=[1., .9, .8], det=[1.]*3)
        self.assertEqual(select(r, [True]*3), [1, 2])
        self.assertEqual(select(r, [True, True, False]), [0])
        self.assertEqual(select(r, [False]*3), [])

    def test_thresholds(self):
        r = dict(links=[[0, 1]], train=[.55, .54], eye=[.55, .7], det=[.32, .9])
        self.assertEqual(select(r, [True]*2), [0])
        with self.assertRaises(ValueError):
            select(r, [True])

    def test_uniform(self):
        x = np.zeros((512, 512, 3), np.uint8)
        np.testing.assert_array_equal(features(x), np.zeros(9))
        with self.assertRaises(ValueError):
            features(x[:42])

    def test_protect_prior(self):
        from portrait_reference_gate_1031 import anchored
        r = dict(links=[[2, 1], [1, 0]], train=[.8, .9, .9],
                 eye=[.8, .9, .9], det=[1.]*3)
        self.assertEqual(anchored(r, [False, True, True]), [0, 1])
        r['det'][0] = .1
        self.assertEqual(anchored(r, [False, True, True]), [1, 2])