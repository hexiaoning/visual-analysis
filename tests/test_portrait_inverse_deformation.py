from unittest import TestCase

import numpy as np

from portrait_inverse_deformation import inverse_displacement


class InverseDeformationTest(TestCase):
    def test_closes_nonuniform_bilinear_deformation(self):
        row, col = np.indices((16, 19))
        field = np.zeros((16, 19, 2))
        field[..., 0] = .8 * np.sin(np.pi * row / 15) * np.sin(np.pi * col / 18)
        field[..., 1] = -.5 * np.sin(np.pi * row / 15) * np.sin(2 * np.pi * col / 18)
        field[[0, -1], :] = 0.
        field[:, [0, -1]] = 0.
        inverse, closure, stretch = inverse_displacement(field)
        self.assertLessEqual(closure, 1.e-5)
        self.assertLess(stretch, 1.)
        self.assertTrue(np.array_equal(inverse[[0, -1]], field[[0, -1]]))
        self.assertLess(inverse[7, 7, 0], 0.)

    def test_rejects_boundary_motion_and_folding(self):
        field = np.zeros((5, 6, 2))
        self.assertEqual(inverse_displacement(field)[1], 0.)
        field[0, 2, 0] = .25
        with self.assertRaises(ValueError):
            inverse_displacement(field)
        field[0, 2, 0] = 0.
        field[2, 2, 0] = 1.2
        with self.assertRaises(ValueError):
            inverse_displacement(field)
