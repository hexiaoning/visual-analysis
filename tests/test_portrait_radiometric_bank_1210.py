import unittest
import cv2
import numpy as np

from portrait_radiometric_bank_1210 import fit, kernel, recover, replay, repair, restore


class RadiometricBankTest(unittest.TestCase):
    def test_camera(self):
        for size, angle in [(4.7, None), (17., .4)]:
            psf = kernel(size, angle)
            self.assertAlmostEqual(float(psf.sum()), 1., places=5)
            np.testing.assert_allclose(psf, psf[::-1, ::-1], atol=1.e-6)
            rng = np.random.default_rng(9)
            pic = rng.integers(20, 230, (512, 512, 3), dtype=np.uint8)
            pic = cv2.GaussianBlur(pic, (0, 0), .9)
            obs = replay(pic, psf, 1.6)
            r, a, score = fit(obs)
            self.assertEqual(a is None, angle is None)
            self.assertLess(abs(r-size), .35)
            self.assertGreater(score, .35)
            z = restore(obs, psf, 1.6)
            self.assertGreater(cv2.PSNR(z, pic), cv2.PSNR(obs, pic))

    def test_border_repair(self):
        pic = np.full((512, 512, 3), 120, 'u1')
        draft = pic.copy()
        draft[:2, :2, :] = 200
        psf = kernel(3., None)
        z = repair(pic, draft, psf, 1., 3)
        def error(x):
            return np.max(cv2.absdiff(pic, replay(x, psf, 1.)))
        self.assertLess(error(z), error(draft))

    def test_flat_and_invalid(self):
        z, meta = recover(np.zeros((512, 512, 3), 'u1'))
        self.assertIsNone(z)
        self.assertFalse(meta['valid'])
        with self.assertRaises(ValueError):
            fit(np.ones((32, 32, 3), 'f'))