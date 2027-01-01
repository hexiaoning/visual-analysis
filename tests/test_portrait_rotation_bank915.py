import unittest

import numpy as np

from portrait_rotation_bank915 import restore_contrast, match_rotations


class RotationBankTest(unittest.TestCase):
    def test_unordered(self):
        images = np.random.default_rng(7).normal(size=(5, 64, 64)).astype('f')
        p = np.stack([images, images[[0, 2, 1, 3, 4]],
                      images[[0, 3, 4, 2, 1]], images[[0, 4, 3, 1, 2]]])
        avg, err = match_rotations(p)
        np.testing.assert_array_equal(avg, images)
        self.assertFalse(err.any())

    def test_keep_anchor(self):
        x = np.zeros((4, 5, 32, 32), 'f')
        x[1:, 0] = 12.
        avg, err = match_rotations(x)
        self.assertTrue((avg[0] == 9.).all())
        self.assertEqual(err[0], 4.5)
        with self.assertRaises(ValueError):
            match_rotations(x[:, :3])
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            match_rotations(x)


    def test_contrast(self):
        x = np.full((2, 32, 32, 3), 50, dtype=np.uint8)
        x[0, :, 16:] = 180
        y = restore_contrast(x)
        np.testing.assert_array_equal(y[1], x[1])
        self.assertLess(y[0, 16, 15, 0], 50)
        self.assertGreater(y[0, 16, 16, 0], 180)
        self.assertLessEqual(abs(y.astype(int)-x).max(),16)
        with self.assertRaises(ValueError):
            restore_contrast(x[0])
