import unittest

import numpy as np

from portrait_polarity_prior_1106 import generate, binocular


class Gaze(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((2, 98, 2), 'f')
        self.face = np.full((512, 512, 3), 148, 'uint8')
        self.mask = np.ones((512, 512), 'f')
        self.y, self.x = np.indices(self.mask.shape)
        for i, u in enumerate((193, 319)):
            k = 60+i*8
            self.p[:, k:k+8] = np.array([[-27,0],[-19,-7],[0,-10],[19,-7],[27,0],
                                          [19,7],[0,10],[-19,7]])+[u,240]
            self.p[:, 96+i] = [u,240]
            self.face[(self.x-u)**2+(self.y-240)**2<12**2] = 32
        self.original = self.face.copy()

    def test_only_aperture_region(self):
        out = generate(self.face, self.p, self.mask)
        self.assertEqual(out.shape, (7, 512, 512, 3))
        np.testing.assert_array_equal(self.face, self.original)
        self.assertTrue(np.all(out[:, 320:] == self.face[320:]))
        self.assertFalse(np.array_equal(out[0], out[4]))

    def test_unstable(self):
        self.p[1, 96:, 1] += 9
        self.assertTrue(np.all(generate(self.face, self.p, self.mask) == self.face))

    def test_support(self):
        self.mask[:, :256] = 0
        out = generate(self.face, self.p, self.mask)
        self.assertTrue(np.all(out[:, :, :256] == self.face[:, :256]))

    def test_dark(self):
        self.face.fill(16)
        self.assertTrue(np.all(generate(self.face, self.p, self.mask) == self.face))

    def test_invalid(self):
        self.p[0, 0] = np.nan
        with self.assertRaises(ValueError):
            generate(self.face, self.p, self.mask)

    def test_binocular(self):
        pic = generate(self.face, self.p, self.mask)[0]
        self.assertTrue(binocular(self.face, pic, self.p))
        pic[:, :256] = self.face[:, :256]
        self.assertFalse(binocular(self.face, pic, self.p))
        self.assertFalse(binocular(self.face, self.face, self.p))