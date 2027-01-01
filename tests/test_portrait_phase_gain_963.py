import unittest

import numpy as np

from portrait_phase_gain_963 import bands, endpoints, example, log_rms


class PhaseGainTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(963)
        self.center = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.delta = rng.normal(0, 6, (512, 512, 4)).astype('f')
        self.gain = np.ones((32, 32, 4), 'f')

    def test_symmetry(self):
        a, b = endpoints(self.center, self.delta, self.gain, 1.)
        np.testing.assert_array_equal(a.astype(int)+b, self.center.astype(int)*2)
        np.testing.assert_array_equal(endpoints(self.center, -self.delta, self.gain, 1.), [b, a])
        self.assertGreater(np.abs(a.astype(float)-b).mean(), 5.)

    def test_zero(self):
        a, b = endpoints(self.center, self.delta, self.gain, 0.)
        np.testing.assert_array_equal(a, self.center)
        np.testing.assert_array_equal(b, self.center)

    def test_time_independent_target(self):
        a = self.center[:, :, 0].astype('f')-128.
        np.testing.assert_allclose(log_rms(bands(a)), log_rms(bands(-a)), atol=1e-5)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            example(self.center, self.center, None)
        with self.assertRaises(ValueError):
            endpoints(self.center, self.delta, self.gain, -1)