from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from portrait_pair_ranker import (
    fit_retrieval_preferences, observation_views, pair_retrieval_features, select_route_candidates,
)


def test_preferences_follow_more_reliable_appearance_pairs():
    directions = [[1., 0.], [1., 0.], [-1., 0.], [0., -1.]]
    weights = fit_retrieval_preferences(directions, [4., 3., 1., 1.])
    assert weights[0] > 0 and weights[1] < 0


def test_pair_features_use_query_visibility_without_leaking_it_between_rows():
    rng = np.random.default_rng(17)
    images = rng.integers(5, 240, (2, 16, 16, 3), dtype=np.uint8)
    views, _ = observation_views(images)
    rows = pair_retrieval_features(views,views,[1.,.5])
    assert rows.shape == (2,2,18)
    np.testing.assert_allclose(rows[0,:,9:], 0.)
    np.testing.assert_allclose(rows[1,:,9:], rows[1,:,:9]*.5)
    np.testing.assert_allclose(rows[[0,1],[0,1],0], [1.,1.], atol=1.e-5)


def test_each_route_reserves_its_slots_without_repeating_candidates():
    orders = [[9, 4, 5, 8], [9, 5, 12, 7], [5, 4, 9, 6]]
    assert select_route_candidates(orders, [1, 2, 1]) == [9, 5, 12, 4]
