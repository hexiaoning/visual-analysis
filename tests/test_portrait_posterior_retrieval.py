import numpy as np

from portrait_posterior_retrieval import residual_descriptor_portfolio


def test_residual_portfolio_keeps_the_center_and_covers_distinct_modes():
    origin = np.array([1., 0., 0.])
    first = np.array([0., 1., 0.])
    second = np.array([0., 0., 1.])
    gallery = np.stack((origin, origin, first, second))
    offsets = np.stack((first - origin, second - origin))
    selected, utility, baseline = residual_descriptor_portfolio(
        gallery, origin, np.zeros(len(gallery)), offsets, [1., 1.], 3, appearance_weight=1.)
    assert list(baseline[:2]) == [0, 1]
    assert selected[0] == 0
    assert set(selected) == {0, 2, 3}
    assert np.all(np.diff(utility) > 0)
