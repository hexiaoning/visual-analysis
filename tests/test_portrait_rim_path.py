import unittest

import numpy as np

from portrait_rim_path import contours, exposure_fit, render, rim_map, blurred_search


class RimTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((512, 512, 3), 130, np.uint8)
        self.p = np.array([256., 236., 58., 38., 16., 0., 0., .76])

    def test_bridge_and_taper(self):
        q = self.p.copy()
        q[6] = .2
        left, right = contours(q[None])[0]
        self.assertAlmostEqual(right[:, 0].min()-left[:, 0].max(), 16., places=4)
        self.assertGreater(np.ptp(right[:, 0]), np.ptp(left[:, 0]))

    def test_no_evidence(self):
        p = blurred_search(self.image)
        self.assertEqual(exposure_fit(self.image, p)[0], 0.)
        for output in render(self.image, [self.image]*4, self.p, 0):
            np.testing.assert_array_equal(output, self.image)

    def test_recover_known_contrast(self):
        m = rim_map(self.p)
        photo = np.rint(self.image-40*m[..., None]).astype(np.uint8)
        strength, score = exposure_fit(photo, np.r_[self.p, 0., 0.])
        self.assertAlmostEqual(strength, 40., delta=.5)
        self.assertGreater(score, 0.)
        shifted = self.p.copy()
        shifted[1] += 32
        self.assertLess(exposure_fit(photo, np.r_[shifted, 0., 0.])[1], score)

    def test_motion_reversal(self):
        photo = np.rint(self.image-30*rim_map(self.p)[..., None]).astype(np.uint8)
        np.testing.assert_allclose(exposure_fit(photo, np.r_[self.p, 14., -9.]),
                                   exposure_fit(photo, np.r_[self.p, -14., 9.]), atol=.001)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            contours(np.zeros((1, 8)))
        with self.assertRaises(ValueError):
            exposure_fit(self.image, np.r_[self.p, 80., 0.])
