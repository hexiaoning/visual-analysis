import unittest

import cv2
import numpy as np

from portrait_power_limit_1126 import constrained
from portrait_parallax_1126 import fit, generate
from portrait_rotational_exposure_1105 import motion


class ParallaxTests(unittest.TestCase):
    def setUp(self):
        noise = np.random.default_rng(1126).normal(128, 90, (512, 512)).astype('f')
        self.a = cv2.GaussianBlur(noise, (0, 0), 1.8)
        self.valid = np.ones_like(self.a)

    def test_stationary(self):
        p = fit(self.a, self.a, self.valid, np.zeros(2))
        np.testing.assert_allclose(p, 0., atol=.01)

    def test_recover_moving_surface(self):
        y, x = np.indices(self.a.shape, dtype='f')
        def project(p):
            flow = motion(x-256, y-283, p[:6])
            return sum(cv2.remap(self.a, x+p[6]+t*flow[..., 0], y+p[7]+t*flow[..., 1],
                                 cv2.INTER_LINEAR) for t in np.linspace(-.5, .5, 7, dtype='f'))/7
        target = project(np.float32([21, 5, 22, -8, 5, 2, 2, -1]))
        initial = np.float32([20, 4, 0, 0, 0, 0, 0, 0])
        p = fit(target, self.a, self.valid, initial[:2])
        def error(q):
            return np.mean((project(q)-target)[165:410, 120:390]**2)
        self.assertLess(error(p), .6*error(initial))
        self.assertGreater(p[2], 0)

    def test_bad_mask(self):
        for valid in (self.valid*0, self.valid*np.nan, self.valid[:30]):
            with self.assertRaises(ValueError):
                fit(self.a, self.a, valid, np.zeros(2))

    def test_invalid_color(self):
        with self.assertRaises(ValueError):
            generate(self.a, self.a, self.valid)

    def test_texture_limits(self):
        flat = np.full((512, 512, 3), 90, 'uint8')
        signal = cv2.cvtColor(self.a.astype('uint8'), cv2.COLOR_GRAY2BGR)
        out = constrained(flat, signal, self.valid)
        self.assertLessEqual(np.abs(out.astype(float)-90).max(), 2)
        np.testing.assert_array_equal(constrained(signal, flat, self.valid*0), signal)
        with self.assertRaises(ValueError):
            constrained(signal, flat, self.valid[:20])