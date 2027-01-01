import unittest

import numpy as np

from portrait_midpoint_readout import correct, fit, moments


class MidpointTests(unittest.TestCase):
    def test_recovery_and_reversal(self):
        rng = np.random.default_rng(4)
        y = np.full((144, 144), 90., 'f')
        x = rng.normal(size=(4, *y.shape)).astype('f')
        target = y+3*x[1]-x[3]
        model = fit(moments(y, x, target))
        estimate = correct(y, x, model)
        self.assertLess(np.std(y+estimate-target), .05)
        x[::2] *= -1.
        np.testing.assert_array_equal(estimate, correct(y, x, model))

    def test_flat_patch(self):
        y = np.zeros((128, 128), dtype='f')
        x = np.zeros((4, *y.shape), dtype='f')
        np.testing.assert_array_equal(fit(moments(y, x, y)), 0.)
        with self.assertRaises(ValueError):
            moments(y, x, y[:1])
