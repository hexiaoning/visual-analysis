import unittest

import cv2
import numpy as np

from portrait_contour_texture import correct


class ContourTextureTest(unittest.TestCase):
    def setUp(self):
        self.flat = np.full((512, 512, 3), 105, 'uint8')
        self.stripes = self.flat.copy()
        self.stripes[::2] += 20
        self.stripes[1::2] -= 20

    def test_identity(self):
        np.testing.assert_array_equal(correct(self.stripes, self.stripes, 2.), self.stripes)

    def test_exposure(self):
        shifted = self.stripes + 42
        np.testing.assert_array_equal(correct(self.flat, shifted, 3.2), self.stripes)

    def test_opposed_edges(self):
        y = self.flat.copy()
        y[:, 256:] += 60
        inv = 255-y
        output = correct(y, inv, 1.6)
        self.assertLess(output[:, 220].mean(), output[:, 290].mean())
        expected = inv.astype('f')-cv2.GaussianBlur(inv.astype('f')-y, (0, 0), 1.6)
        np.testing.assert_allclose(output, expected, atol=.51)

    def test_invalid(self):
        for radius in (0., 20., np.nan):
            with self.assertRaises(ValueError):
                correct(self.flat, self.flat, radius)
        with self.assertRaises(ValueError):
            correct(self.flat[0], self.flat, 1.)

    def test_copy_reference(self):
        from portrait_contour_texture import reference_differences
        copies = [self.flat]*4
        audit = reference_differences(self.flat, copies, [(0, 3)])
        self.assertFalse(audit[0]['passed'])
        self.assertEqual(audit[0]['levels'], [0.]*4)
        with self.assertRaises(ValueError):
            reference_differences(self.flat, copies, [(1, 1)])