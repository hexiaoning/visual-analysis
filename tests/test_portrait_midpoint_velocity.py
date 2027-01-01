import unittest
import numpy as np

from portrait_midpoint_velocity import midpoint_velocity


class MidpointVelocityTests(unittest.TestCase):
    def test_translation_and_time_reversal(self):
        a = np.full((24, 32, 2), [6., -2.], dtype='f')
        v = midpoint_velocity(a, -a)
        self.assertEqual(v.shape, (2, 6, 8))
        np.testing.assert_allclose(v[0], -3.)
        np.testing.assert_allclose(v[1], 1.)
        np.testing.assert_allclose(midpoint_velocity(-a, a), -v)
        np.testing.assert_allclose(midpoint_velocity(a, a), 0.)
        self.assertLess(abs(midpoint_velocity(a, a*0)).max(), .02)

    def test_invalid_flow(self):
        a = np.zeros((32, 32, 2), 'f')
        with self.assertRaises(ValueError):
            midpoint_velocity(a, a[:30])
        a[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            midpoint_velocity(a, a)
