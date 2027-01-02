import unittest

import cv2
import numpy as np

from portrait_contour_fusion_1215 import estimate, fuse, steer


class ContourTests(unittest.TestCase):
    def test_flat(self):
        for value in [0, 128, 255]:
            flat = np.full((512, 512, 3), value, 'u1')
            out, sigma = fuse(flat, flat)
            self.assertEqual(sigma, 0.)
            np.testing.assert_array_equal(out, flat)
            np.testing.assert_array_equal(steer(flat, flat), flat)

    def test_reject_invalid(self):
        p = np.zeros((512, 512, 3), 'u1')
        for fun in [fuse, steer]:
            with self.assertRaises(ValueError):
                fun(p[::2], p)
            with self.assertRaises(ValueError):
                fun(p, p.astype('f'))

    def test_band_decay(self):
        rng = np.random.default_rng(15)
        f = np.fft.fftfreq(512)
        power = np.maximum(.002, np.hypot(f[:, None], f))
        image = np.fft.ifft2(np.fft.fft2(rng.normal(size=power.shape))/power).real
        for sigma in (2., 4.):
            self.assertAlmostEqual(estimate(cv2.GaussianBlur(image, (0, 0), sigma)),
                                   sigma, delta=.5)

    def test_shifted_contours(self):
        original = np.full((512, 512, 3), 164, 'u1')
        for x in (180, 320):
            cv2.ellipse(original, (x, 225), (32, 12), 0, 0, 360, (31, 35, 40), -1)
        obs = cv2.GaussianBlur(original, (0, 0), 3.)
        prior = np.roll(original, 4, axis=1)
        result = steer(obs, prior)
        self.assertLess(cv2.norm(original, result), cv2.norm(original, prior))
        np.testing.assert_array_equal(result, steer(obs, prior))

    def test_periodic_patch(self):
        from portrait_contour_fusion_1215 import attenuate
        from portrait_display_probes_1115 import periodicity
        x = np.arange(512)
        stripe = np.rint(128+12*np.cos(x*np.pi/2)).astype('u1')
        pic = np.tile(stripe[None, :, None], (512, 1, 3))
        out = attenuate(pic)
        self.assertLess(periodicity(out), periodicity(pic))
        self.assertLess(abs(out.mean()-128.), 1.)
        flat = np.full_like(pic, 128)
        np.testing.assert_array_equal(attenuate(flat), flat)