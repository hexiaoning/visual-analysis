import unittest

import numpy as np

from portrait_shutter_trace import matched_length, shutter_variants


class ShutterTraceTests(unittest.TestCase):
    def setUp(self):
        self.fits = np.array([[[4., 179., .4]]*4, [[5., 1., .45]]*4])

    def test_covariance_trace_is_preserved(self):
        length = np.array([4., 6., 12.])
        sigma = np.array([.31, .5, .43])
        new = matched_length(length, sigma, .48)
        np.testing.assert_allclose(length**2/12.+2*sigma**2, new**2/12.+2*.48**2)
        np.testing.assert_allclose(matched_length(new, .48, sigma), length)

    def test_trial_families_wrap_angles_and_repeat(self):
        a = np.stack(list(shutter_variants(self.fits)))
        self.assertEqual(a.shape, (79, 4, 3))
        self.assertTrue(np.all(a[..., 0] > 0))
        self.assertTrue(np.all((a[..., 2] >= .30) & (a[..., 2] <= .53)))
        self.assertLess(np.max(abs((a[..., 1]+90.) % 180.-90.)), 4.51)
        self.assertGreater(np.ptp(a[16, :, 1]), 0.)
        np.testing.assert_array_equal(a, np.stack(list(shutter_variants(self.fits))))
        np.testing.assert_allclose(a, np.stack(list(shutter_variants(self.fits[::-1]))))
        trace = np.mean(self.fits[..., 0]**2/12.+2.*self.fits[..., 2]**2, axis=0)
        for frame in a[1:15:3]:
            np.testing.assert_allclose(frame[:, 0]**2/12.+2.*frame[:, 2]**2, trace)

    def test_no_unsupported_blur(self):
        for args in [(0., .31, .31), (1., .1, .5), (4., -.1, .3), (4., .3, np.nan)]:
            with self.assertRaises(ValueError):
                matched_length(*args)
        for bad in (self.fits[:, :3], self.fits[:0], self.fits*np.nan, self.fits*.01):
            with self.assertRaises(ValueError):
                next(shutter_variants(bad))
        self.fits[1, 3, 1] = 89.
        with self.assertRaises(ValueError):
            next(shutter_variants(self.fits))
