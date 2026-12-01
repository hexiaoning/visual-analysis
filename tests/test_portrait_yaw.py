import unittest

import numpy as np

from portrait_yaw import yaw_offsets


class PortraitYawTests(unittest.TestCase):
    def test_projected_offsets_agree_with_full_spatial_yaw(self):
        center = np.array([3., -6., 1.])
        cloud = np.array([[3., -6., 1.], [10., 0., -2.], [-4., 10., 9.]])
        for degrees in (-36, -12, 0, 24, 75):
            with self.subTest(yaw=degrees):
                angle = np.radians(degrees)
                cosine, sine = np.cos(angle), np.sin(angle)
                matrix = np.array([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]])
                rotated = (cloud-center) @ matrix.T + center
                np.testing.assert_allclose(yaw_offsets(cloud, degrees, center),
                                           rotated[:, :2]-cloud[:, :2], atol=1.e-12)
                np.testing.assert_array_equal(yaw_offsets(cloud, degrees, center)[0], (0., 0.))

    def test_frontmost_points_move_more_in_opposite_directions(self):
        points = np.array([[0, 4, 1], [0, 4, 9], [0, 4, 20]])
        left = yaw_offsets(points, -24, (0, 4, 0))
        right = yaw_offsets(points, 24, (0, 4, 0))
        np.testing.assert_array_equal(left, -right)
        self.assertTrue(np.all(np.diff(right[:, 0]) > 0))

    def test_yaw_requires_a_finite_scalar_and_camera_space_points(self):
        for vertices, angle in (([[1, 2]], 12), ([[1, 2, 3]], [12]), ([[1, 2, 3]], np.inf)):
            with self.assertRaises(ValueError):
                yaw_offsets(vertices, angle, (0, 0, 0))
