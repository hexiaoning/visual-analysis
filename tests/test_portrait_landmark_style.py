import unittest

import numpy as np

from portrait_landmark_style import landmark_part_descriptors, landmark_style_features, steer_portrait_styles


class PortraitLandmarkStyleTests(unittest.TestCase):
    def test_landmark_features_are_invariant_to_similarity_transform(self):
        landmarks = np.random.default_rng(18).uniform(100., 200., (1, 98, 2)).astype(np.float32)
        landmarks[:, 60:68, 0] -= 40.
        landmarks[:, 68:76, 0] += 40.
        angle = .4
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        transformed = 1.35 * landmarks @ rotation + [10., -8.]
        np.testing.assert_allclose(landmark_style_features(landmarks), landmark_style_features(transformed), atol=1.e-6)

    def test_regional_profiles_match_reflected_and_relabelled_landmarks(self):
        original = np.random.default_rng(27).uniform(80., 200., (2, 98, 2)).astype(np.float32)
        original[:, 60:68, 0] -= 45.
        original[:, 68:76, 0] += 45.
        mirrored = original.copy()
        mirrored[..., 0] = 511. - mirrored[..., 0]
        mirrored[:, 60:76] = mirrored[:, [*range(68, 76), *range(60, 68)]]
        np.testing.assert_allclose(landmark_part_descriptors(original, reflected=True),
                                   landmark_part_descriptors(mirrored), atol=2.e-6)

    def test_geometry_steering_keeps_unselected_layers_and_bounds_movement(self):
        source = np.array([[[2., 4.], [3., 8.], [5., 7.]], [[1., 6.], [2., 5.], [3., 4.]]])
        origin = np.array([[0., 4.], [2., 5.]])
        target = np.array([[1., 5.], [1., 4.]])
        result = steer_portrait_styles(source, origin, target, [1., .5, 0.], strength=1., max_rms=.25)
        expected = np.array([[[.25, .25], [.125, .125], [0., 0.]], [[-.25, -.25], [-.125, -.125], [0., 0.]]])
        np.testing.assert_array_equal(result - source, expected)
