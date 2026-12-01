import unittest

import numpy as np

from portrait_appearance_prior import choose_appearance_anchors, guard_appearance_motion, visible_style_axes


class PortraitAppearancePriorTests(unittest.TestCase):
    def test_nearest_anchor_is_retained_and_a_different_appearance_is_selected(self):
        points = np.array([[1., 0.], [1., 0.], [0., 1.]])
        selected, coverage = choose_appearance_anchors(points, [.1, .2, .3], 2, width=1., relevance=.4)
        self.assertEqual(selected, [0, 2])
        self.assertLess(coverage[0], coverage[1])

    def test_guard_only_reduces_the_selected_style_components(self):
        axes = visible_style_axes([[4., 0.], [0., 1.], [0., 0.]], 1)
        changes = np.array([[2., 3., 4.], [-3., 1., 2.]])
        after = guard_appearance_motion(changes, axes, strength=.75)
        np.testing.assert_allclose(after[:, 0], changes[:, 0] * .25)
        np.testing.assert_allclose(after[:, 1:], changes[:, 1:])
        self.assertTrue(np.all(np.linalg.norm(after, axis=1) < np.linalg.norm(changes, axis=1)))

    def test_rejects_nonunit_embeddings_and_nonorthogonal_axes(self):
        with self.assertRaises(ValueError):
            choose_appearance_anchors([[2., 0.]], [1.], 1, width=1., relevance=.4)
        with self.assertRaises(ValueError):
            guard_appearance_motion([[1., 2.]], [[1., 0.], [1., 0.]], strength=.5)
