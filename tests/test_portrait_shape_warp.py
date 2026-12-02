import unittest

import numpy as np

from portrait_shape_warp import (
    portrait_landmark_displacement, supported_affine_displacement, supported_landmark_displacement, supported_translation_displacement,
    symmetric_layout_modes, warp_portrait_landmarks,
)


class PortraitShapeWarpTests(unittest.TestCase):
    def test_symmetric_layout_modes_cover_both_signs_of_the_measured_axis(self):
        center = np.array([[23., 26.], [40., 26.], [32., 42.]])
        horizontal = np.array([[2., 0.], [1., 0.], [0., 3.]])
        active = np.array([True, True, False])
        middle, positive, negative = symmetric_layout_modes(
            [center - horizontal, center, center + horizontal], active)
        np.testing.assert_array_equal(middle, center)
        np.testing.assert_allclose(positive - middle, [[6., 0.], [3., 0.], [0., 0.]])
        np.testing.assert_allclose(middle - negative, positive - middle)

    def test_supported_field_reapplies_the_derivative_bound_at_the_mask_edge(self):
        points = np.array([[23., 26.], [40., 26.], [32., 42.]])
        shifted = points + [9., 0.]
        mask = np.zeros((65, 65), dtype=np.float32)
        mask[20:48, 18:46] = 1.
        field, scale = supported_landmark_displacement(mask.shape, points, shifted, mask)
        np.testing.assert_array_equal(field[mask == 0.], 0.)
        self.assertTrue(np.any(field[mask == 1.] != 0.))
        self.assertLess(scale, 1.)
        x = np.abs(np.diff(field, axis=1)).max(axis=(0, 1))
        y = np.abs(np.diff(field, axis=0)).max(axis=(0, 1))
        self.assertLessEqual(float((x + y).max()), .851)

    def test_supported_translation_keeps_inverse_direction_and_protects_the_mask_boundary(self):
        mask = np.zeros((20, 28), dtype=np.float32)
        mask[5:15, 7:21] = 1.
        field, scale = supported_translation_displacement(mask, [6., -3.])
        self.assertLess(scale, 1.)
        np.testing.assert_array_equal(field[mask == 0.], 0.)
        np.testing.assert_allclose(field[10, 12], [-6. * scale, 3. * scale])
        x = np.abs(np.diff(field, axis=1)).max(axis=(0, 1))
        y = np.abs(np.diff(field, axis=0)).max(axis=(0, 1))
        self.assertLessEqual(float((x + y).max()), .851)
        np.testing.assert_allclose(supported_translation_displacement(np.ones_like(mask), [3., 0.])[0][10, 12], [-3., 0.])

    def test_inverse_field_moves_inner_texture_and_preserves_boundary(self):
        points = np.array([[23., 26.], [40., 26.], [32., 42.]])
        shifted = points + [3., 0.]
        grid = np.indices((65, 65), dtype=np.uint8)[1]
        image = np.repeat(grid[..., None], 3, axis=-1)
        moved, fraction = warp_portrait_landmarks(image, points, shifted)
        self.assertEqual(fraction, 1.)
        self.assertLessEqual(abs(int(moved[26, 26, 0]) - 23), 1)
        np.testing.assert_array_equal(moved[[0, -1]], image[[0, -1]])
        np.testing.assert_array_equal(moved[:, [0, -1]], image[:, [0, -1]])

    def test_affine_displacement_inverts_scale_and_preserves_the_support(self):
        support = np.ones((24, 24), dtype=np.float32)
        matrix = [[1.25, 0., 2.], [0., 1., -1.]]
        field, fraction = supported_affine_displacement(support, matrix)
        self.assertEqual(fraction, 1.)
        np.testing.assert_allclose(field[10, 12], [-4., 1.])
        support[[0, -1]] = 0.
        field, fraction = supported_affine_displacement(support, matrix)
        self.assertLess(fraction, 1.)
        np.testing.assert_array_equal(field[[0, -1]], 0.)
        with self.assertRaisesRegex(ValueError, "orientation-preserving"):
            supported_affine_displacement(support, [[-1., 0., 0.], [0., 1., 0.]])

    def test_derivative_limit_and_exact_identity(self):
        points = np.array([[25., 24.], [26., 24.], [32., 42.]])
        moved = points + [[18., 0.], [-18., 0.], [0., -8.]]
        field, fraction = portrait_landmark_displacement((65, 65), points, moved)
        self.assertLess(fraction, 1.)
        dx = np.abs(np.diff(field, axis=1)).max(axis=(0, 1))
        dy = np.abs(np.diff(field, axis=0)).max(axis=(0, 1))
        self.assertLessEqual(float((dx + dy).max()), .851)
        image = np.random.default_rng(141).integers(0, 256, (65, 61, 3), np.uint8)
        unchanged, _ = warp_portrait_landmarks(image, points, points)
        np.testing.assert_array_equal(unchanged, image)
