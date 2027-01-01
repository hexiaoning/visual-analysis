import unittest

import numpy as np

from portrait_angular_953 import fit_motion, estimate_motion, generate, restore_midpoint


class AngularTests(unittest.TestCase):
    def test_signed_solution(self):
        a = np.random.default_rng(953).normal(size=(1200, 4))
        target = np.array([1., 3., -.5, 1.])
        b = (a@target)**2
        b[:8] = 1000.
        for sign in (-1, 1):
            start = sign*np.array([.8, 2.5, 0., 0.])
            actual = fit_motion(a, b, start)
            np.testing.assert_allclose(actual, sign*target, atol=.04)

    def test_no_evidence(self):
        x = np.full((512, 512, 3), 90, np.uint8)
        views, v, error = generate(x)
        self.assertEqual(views.shape, (7, 512, 512, 3))
        self.assertTrue((views == 90).all())
        self.assertEqual(error, 0.)
        np.testing.assert_array_equal(v, np.zeros(4))

    def test_midpoint(self):
        x = np.random.default_rng(17).integers(0, 256, (512, 512, 3), np.uint8)
        views, v, error = generate(x)
        center, motion, rms = restore_midpoint(x)
        np.testing.assert_array_equal(center, views[1])
        np.testing.assert_array_equal(v, motion)
        self.assertEqual(error, rms)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            estimate_motion(np.zeros((512, 512)))
        with self.assertRaises(ValueError):
            fit_motion(np.zeros((32, 4)), np.zeros(31), np.zeros(4))
