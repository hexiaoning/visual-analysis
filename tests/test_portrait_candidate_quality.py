import numpy as np

from portrait_candidate_quality import block_boundary_excess, landmark_view_instability, quality_weighted_cover


def test_block_boundary_measure_distinguishes_grid_artifacts_from_a_ramp():
    x = np.arange(32, dtype=np.uint8)
    ramp = np.broadcast_to((x * 4)[None, :, None], (32, 32, 3))
    tiles = np.broadcast_to(((x // 8) * 32)[None, :, None], ramp.shape)
    assert block_boundary_excess(ramp, 8) == 0.
    assert block_boundary_excess(tiles, 8) > 20.


def test_landmark_instability_is_normalized_by_face_scale():
    marks = np.zeros((2, 98, 2))
    marks[:, 68:76, 0] = 40.
    assert landmark_view_instability(marks) == 0.
    marks[1, 76:96, 1] = 6.
    before = landmark_view_instability(marks)
    assert before > 0.
    assert landmark_view_instability(marks * 3.) == before


def test_cover_balances_lineages_without_giving_poor_representatives_priority():
    distances = np.full((4, 4), 20.)
    np.fill_diagonal(distances, 0.)
    lineage = ["a", "a", "a", "b"]
    selected, objective = quality_weighted_cover(distances, [1., 1., 1., 1.], lineage, 1)
    assert selected == [3]
    assert .49 < objective[0] < .51
    selected, _ = quality_weighted_cover(distances, [1., 1., 1., .1], lineage, 1)
    assert selected == [0]
