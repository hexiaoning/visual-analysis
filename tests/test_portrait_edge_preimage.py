import unittest

import numpy as np

from portrait_edge_preimage import protect_draft_edges
from portrait_preimage import BlockMeanCamera


class PortraitEdgePreimageTests(unittest.TestCase):
    def test_preserves_spatial_differences_under_per_channel_shifts(self):
        draft = np.full((2, 2, 3), [40, 80, 120], np.uint8)
        draft[0, 1] = [67, 101, 137]
        camera = BlockMeanCamera(2)
        observation = np.array([[[80, 126, 165]]], np.uint8)
        start = camera.project_smooth(observation, draft)
        result, guard, count = protect_draft_edges(camera, observation, draft, start,
                                                   [[7], [0]], [[0, 0]], maximum_fraction=.5)
        self.assertTrue(camera.contains(observation, result))
        np.testing.assert_array_equal(guard, [[True, True], [False, False]])
        np.testing.assert_array_equal(count, [[1]])
        np.testing.assert_array_equal(np.diff(result[0].astype(int), axis=0), np.diff(draft[0].astype(int), axis=0))

    def test_reduces_prefix_when_preserving_the_edge_is_impossible(self):
        draft = np.full((2, 2, 3), 25, np.uint8)
        draft[0, 1] = 210
        camera = BlockMeanCamera(2)
        observation = np.zeros((1, 1, 3), np.uint8)
        start = np.zeros_like(draft)
        result, guard, count = protect_draft_edges(camera, observation, draft, start,
                                                   [[7], [0]], [[0, 0]], maximum_fraction=.5)
        np.testing.assert_array_equal(result, start)
        self.assertFalse(guard.any())
        np.testing.assert_array_equal(count, [[0]])

    def test_compatible_neighbors_share_shift_on_a_selected_boundary(self):
        draft = np.full((2, 4, 3), 100, np.uint8)
        draft[0, :, :] = np.array([80, 90, 118, 130])[:, None]
        camera = BlockMeanCamera(2)
        observation = np.array([[[75]*3, [132]*3]], np.uint8)
        start = camera.project_smooth(observation, draft)
        east, south = [[9, 14, 9], [0, 0, 0]], [[0, 0, 0, 0]]
        result, guard, count = protect_draft_edges(camera, observation, draft, start, east, south,
                                                   maximum_fraction=.5, join_boundaries=True)
        self.assertTrue(camera.contains(observation, result))
        np.testing.assert_array_equal(count, [[1, 1]])
        self.assertTrue(guard[0].all())
        np.testing.assert_array_equal(np.diff(result[0].astype(int), axis=0),
                                      np.diff(draft[0].astype(int), axis=0))

        original, _, _ = protect_draft_edges(camera, observation, draft, start, east, south,
                                              maximum_fraction=.5)
        bounded, _, _ = protect_draft_edges(camera, observation, draft, start, east, south,
                                             maximum_fraction=.5, join_boundaries=True, join_slack=0)
        np.testing.assert_array_equal(original, bounded)
