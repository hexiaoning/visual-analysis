import numpy as np

from portrait_seam import content_seam_masks, transition_risk


def test_seam_avoids_an_expensive_edge_and_matches_control_area():
    row = np.linspace(0., 1., 25, dtype=np.float32)
    mask = np.broadcast_to(row, (32, len(row)))
    risk = np.ones(mask.shape, np.float32)
    risk[:16, 10:16] = 30.
    optimized, control = content_seam_masks(mask, risk, cell=1, feather=2.)
    for candidate in (optimized, control):
        assert (candidate[mask == 0.] == 0.).all()
        assert (candidate[mask >= .80] == 1.).all()
        assert np.count_nonzero((candidate > 0.) & (candidate < 1.)) < np.count_nonzero((mask > 0.) & (mask < 1.))
    assert (optimized > .5).sum() == (control > .5).sum()
    crossing = (optimized[:, :-1] > .5) != (optimized[:, 1:] > .5)
    assert not crossing[:16, 10:15].any()
    assert not np.array_equal(optimized, control)


def test_transition_risk_detects_edges_and_color_disagreement():
    base = np.full((32, 32, 3), 60, np.uint8)
    source = base.copy()
    source[:, 12:18] = 220
    risk = transition_risk(base, source)
    assert risk[:, :8].max() == 1.
    assert risk[16, 13] > 1.
    assert risk[16, 12] > risk[16, 13]
