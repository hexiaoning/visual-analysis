import unittest
import numpy as np
from portrait_band_reliability_1075 import pool
from portrait_wavelet_dose_1093 import adjust, split, calibrate


class DetailDoseTests(unittest.TestCase):
    def test_response(self):
        rng = np.random.default_rng(1093)
        x = rng.normal(120., 4., (512, 512)).astype('f')
        def power(y):
            return np.sqrt(np.stack([pool(z*z) for z in split(y)], -1)+.04)
        target = power(x)*[1.4, 1.1, 1.]
        updated = x+adjust(x, target)
        self.assertLess(np.abs(power(updated)-target).mean(), np.abs(power(x)-target).mean())
        self.assertLess(np.abs(adjust(x, power(x))).max(), .001)

    def test_support(self):
        a = np.random.default_rng(1).integers(256, size=(9, 512, 512, 3), dtype='uint8')
        support = np.ones((512, 512), 'f')
        support[:, 200:220] = 0
        model = np.zeros((25, 6), 'f')
        out = calibrate(a[0], a, support, model)
        np.testing.assert_array_equal(a[0], out[0])
        np.testing.assert_array_equal(a[:, :, 200:220], out[:, :, 200:220])
        self.assertLessEqual(np.abs(out.astype(float)-a).max(), 24.)
        self.assertFalse(np.array_equal(out, a))
        with self.assertRaises(ValueError):
            calibrate(a[0], a[:4], support, model)