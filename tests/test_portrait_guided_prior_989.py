import unittest

import cv2
import numpy as np

from portrait_guided_prior_989 import compose, field, register, supported


class TestPrior(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(4).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        self.face = cv2.GaussianBlur(x, (0, 0), 2.)

    def test_flat_no_invention(self):
        x = np.full_like(self.face, 83)
        np.testing.assert_array_equal(field(x), 0.)
        np.testing.assert_array_equal(supported(x, self.face), x)

    def test_registration_direction(self):
        shifted = np.roll(self.face, (3, -4), axis=(0, 1))
        restored = register(self.face, shifted)
        roi = np.s_[100:410, 100:410]
        def distance(pic):
            return np.mean(np.abs(pic[roi].astype('f')-self.face[roi]))
        self.assertLess(distance(restored), distance(shifted)*.5)
        np.testing.assert_array_equal(register(self.face, self.face), self.face)

    def test_guard_and_copies(self):
        src = self.face
        _, _, veto = compose(src, src, src, src, src, lambda x: .1)
        self.assertEqual(veto['ids'], [1])
        _, _, match = compose(src, src, src, src, src, lambda x: .99)
        self.assertEqual(match['ids'], [2])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            field(self.face[::2])
        with self.assertRaises(ValueError):
            compose(*([self.face]*5), lambda x: np.nan)


class TestTone(unittest.TestCase):
    def test_flat_and_saturation(self):
        from portrait_tone_prior_989 import neutralize
        x = np.full((512, 512, 3), 60, np.uint8)
        np.testing.assert_array_equal(neutralize(x), x)
        x[:, :256] = [0, 0, 240]
        x[:, 256:] = [160, 160, 255]
        result = neutralize(x)
        self.assertEqual(result.dtype, np.uint8)
        self.assertLess(np.ptp(result[250, 125]), np.ptp(x[250, 125]))

    def test_probes_invert_geometry(self):
        from portrait_tone_prior_989 import probes
        source = np.full((512, 512, 3), 50, np.uint8)
        source[222:245, 160:182] = 220
        result = probes(source, source, lambda pic: pic)
        self.assertEqual(result.shape, (4, 512, 512, 3))
        for pic in result:
            y, x = np.where(pic[:, :, 0] > 165)
            self.assertAlmostEqual(x.mean(), 170.5, delta=1.)
            self.assertAlmostEqual(y.mean(), 233., delta=1.)