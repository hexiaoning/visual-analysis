import unittest

import numpy as np

from portrait_context_pair import predict
from portrait_rotation_context import extrapolations, orientations


class RotationContextTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.src = rng.integers(0, 256, (32, 47, 3), np.uint8)
        self.kernel = np.array([[0., 0., 1.], [0., 2., 0.], [1., 0., 0.]])
        self.weights = [(np.zeros((6, 19, 3, 3), np.float32), np.zeros(6, np.float32))]

    def test_rotate_camera_and_reverse_output(self):
        result = orientations(self.src, self.kernel, self.weights)
        expected = predict(self.src, self.kernel, self.weights)
        self.assertEqual(result.shape, (8, 2, 32, 47, 3))
        for estimate in result:
            np.testing.assert_allclose(estimate, expected, atol=1.e-4, rtol=1.e-5)

    def test_distinct_modes_and_known_zero_scale(self):
        constant = np.full_like(self.src, 117)
        self.weights[0][1][3:] = 1.
        rows = dict(extrapolations(constant, self.kernel, self.weights, constant))
        self.assertEqual(len(rows), 36)
        np.testing.assert_allclose(rows['consensus/0/1.0/0.0'], 117., atol=1.e-4)
        np.testing.assert_allclose(rows['consensus/1/1.0/1.0'], 119.5, atol=1.e-4)
        np.testing.assert_allclose(rows['symmetry/7/2.0'], 119.5, atol=1.e-4)
