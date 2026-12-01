import unittest

import numpy as np

from portrait_rank_depth import rank_depth_bins, select_rank_depth


class PortraitRankDepthTests(unittest.TestCase):
    def test_depth_follows_best_view_and_records_cross_view_agreement(self):
        order = np.array([[0, 3, 0], [1, 1, 2], [2, 2, 3], [3, 0, 1]])
        depth, shared, rank = rank_depth_bins(order, [.27, .55])
        np.testing.assert_array_equal(depth, [0, 1, 1, 0])
        np.testing.assert_array_equal(shared, [True, True, False, False])
        np.testing.assert_allclose(rank, [.125, .375, .375, .125])

    def test_includes_distinct_supported_appearance_beyond_the_default_leader(self):
        order = np.array([[0, 3], [1, 0], [2, 2], [3, 1]])
        visible = np.eye(4)
        visible[:2, :2] = 1.
        rates = [[.8, .8], [.03, .10], [.01, .01]]
        picks, trajectory = select_rank_depth(order, visible, rates, [.28, .60], 2, maximum_depth=.75)
        np.testing.assert_array_equal(picks, [0, 3])
        self.assertGreater(trajectory[1], trajectory[0])

    def test_extension_preserves_prefix_and_uses_original_gallery_depths(self):
        order = np.column_stack((np.arange(6), [0, 1, 3, 5, 4, 2]))
        rates = [[.8, .8], [.2, .2], [.01, .01]]
        members = [5, 0, 4, 1]
        selected, _ = select_rank_depth(order, np.eye(4), rates, [.2, .4], 3, maximum_depth=.55,
                                        initial=[1, 0], members=members)
        np.testing.assert_array_equal(selected, [1, 0, 5])
