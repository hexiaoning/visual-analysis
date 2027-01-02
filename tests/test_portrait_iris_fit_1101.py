import unittest
import cv2
import numpy as np
from portrait_iris_fit_1101 import eye, fit, generate, render


class IrisTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((512, 512, 3), 150, 'uint8')
        self.valid = np.ones((512, 512), 'f')
        self.params = (.8, (18, 6, -3, 2., 2.), ((.8, 193, 240, 0., 1.), (.8, 319, 240, 0., 1.)))

    def test_closed(self):
        a, b = eye(0, 0, 0, 0.)
        self.assertFalse(b.any())
        self.assertTrue((a < 0).any())

    def test_dir(self):
        a, b = eye(18, 6, -3, 0.)
        _, c = eye(18, -6, -3, 0.)
        self.assertGreater(np.where(b>.5)[1].mean(), np.where(c>.5)[1].mean()+7.)

    def test_recovery(self):
        y = self.raw[..., 0].copy()
        pattern = cv2.GaussianBlur(eye(18, 6, -3, 0.)[0], (0, 0), 1.5)
        for x in (193, 319):
            y[208:272, x-48:x+48] = np.rint(150+pattern).astype('uint8')
        result = fit(y)
        self.assertGreater(result[0][0], .95)
        self.assertEqual(result[0][1][:3], (18, 6, -3))

    def test_unsupported(self):
        self.valid[:, :256] = 0.
        z = render(self.raw, self.raw, self.valid, self.params, .8)
        self.assertTrue((z[:, :256] == 150).all())
        self.assertTrue((z[:, 256:] != 150).any())
        self.assertTrue((z[287:] == 150).all())
        self.assertTrue((self.raw == 150).all())

    def test_constant(self):
        z, p = generate(self.raw, self.raw, self.valid)
        self.assertFalse(p)
        self.assertEqual(len(z), 1)
        np.testing.assert_array_equal(z[0], self.raw)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            eye(30, 0, 0, 0.)
        with self.assertRaises(ValueError):
            fit(self.raw)
        with self.assertRaises(ValueError):
            render(self.raw, self.raw, self.valid, self.params, 1.2)

    def test_opening_strata(self):
        z = self.raw[..., 0].copy()
        pattern = cv2.GaussianBlur(eye(12, 0, -3, 0.)[0], (0, 0), 5.)
        for x in (193, 319):
            z[208:272, x-48:x+48] = np.rint(150+pattern).astype('uint8')
        rows = fit(z, stratified=True)
        heights = [q[1][0] for q in rows]
        self.assertLessEqual(len(rows), 4)
        self.assertIn(12, heights)
        self.assertGreaterEqual(max(heights), 18)
        self.assertLessEqual(min(heights), 6)