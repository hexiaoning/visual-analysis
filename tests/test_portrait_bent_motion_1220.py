import unittest
import cv2
import numpy as np

from portrait_bent_motion_1220 import fit, invert, kernel, power, recover, spread
from portrait_radiometric_bank_1210 import replay


class MotionTests(unittest.TestCase):
    def test_mirrored_power(self):
        x = np.linspace(-.4, .4, 50)
        np.testing.assert_allclose(power(x, .03, 15, .9, 3), power(x, .03, 15, .9, -3))
        a, b = (kernel(15., .9, s) for s in (3., -3.))
        self.assertAlmostEqual(float(a.sum()), 1., places=5)
        np.testing.assert_allclose(a, b[::-1, ::-1], atol=1.e-6)
        self.assertGreater(np.linalg.norm(a-b), .1)

    def test_flat(self):
        pic = np.full((512, 512, 3), 90, 'u1')
        result, report = recover(pic)
        self.assertIsNone(result)
        self.assertFalse(report['valid'])

    def test_shape(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((64, 64, 3), 'u1'))
        with self.assertRaises(ValueError):
            kernel(42., 0., 2.)

    def test_phase(self):
        rng = np.random.default_rng(1220)
        ref = np.full((512, 512, 3), 128, 'u1')
        for k in range(300):
            x, y = rng.integers(50, 462, 2)
            color = int(rng.integers(42, 216))
            cv2.circle(ref, (x, y), int(rng.integers(3, 24)), (color,)*3, -1)
        ref = cv2.GaussianBlur(ref, (5, 5), .75)
        psf = kernel(18., 1.25, 3.)
        pic = replay(ref, psf, 1.7)
        right = invert(pic, psf)
        wrong = invert(pic, psf[::-1, ::-1])
        self.assertLess(spread(right), spread(wrong))
        self.assertGreater(cv2.PSNR(right, ref), cv2.PSNR(pic, ref))
        length, angle, rise, score = fit(pic)
        self.assertLess(abs(length-18.), 1.)
        self.assertLess(abs(angle-1.25), .07)
        self.assertLess(abs(rise-3.), .7)