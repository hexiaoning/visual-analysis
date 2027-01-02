import unittest
from unittest.mock import patch

import numpy as np

from portrait_backprojection_1204 import correct, fit, generate, screened, texture_gain


class Backprojection(unittest.TestCase):
    def setUp(self):
        self.x = np.full((512,512,3), 130, 'u1')
        self.weights = np.zeros((3,128,3), 'f')

    def test_fit(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(512, 16)).astype('f')
        y = x[:, :3]
        np.testing.assert_allclose(x@fit(x,y), y, atol=.025)

    def test_no_signal(self):
        out, profile = correct(self.x, self.x, self.weights)
        self.assertEqual(profile, 'unsupported')
        np.testing.assert_array_equal(out, self.x)
        self.weights[1,2,2] = np.nan
        with self.assertRaises(ValueError):
            correct(self.x, self.x, self.weights)

    def test_reject_grid_even_if_decoder_would_accept(self):
        bad = self.x.copy()
        bad[:,::3] = 0
        self.assertGreater(texture_gain(self.x, bad), 1.6)
        with patch('portrait_backprojection_1204.correct', return_value=(bad, 'grid')):
            for previous in (True, False):
                out, info = screened(self.x, self.x, self.weights,
                                     lambda *_: self.fail('unexpected scoring'), previous)
                self.assertFalse(info['changed'])
                if previous:
                    np.testing.assert_array_equal(out,self.x)
                else:
                    self.assertIsNone(out)

    def test_recheck_pair(self):
        a = self.x.copy()
        b = self.x+12
        with patch('portrait_carrier_1203.bank', return_value=np.stack([a,b])):
            reports = iter([dict(ids=[0,1]), dict(ids=[1])])
            out, _ = generate(a, None, self.weights, lambda *_: next(reports))
            self.assertEqual(len(out),1)
            np.testing.assert_array_equal(out[0],b)