import numpy as np
import pytest

from portrait_cascade_guide import CASCADE_SCALES, cascade_guide, cascade_regions, mix_regional_replay
from portrait_preimage import BlockMeanCamera


def test_constant_proposal_cannot_replace_the_observed_tone():
    proposal = np.full((64, 64, 3), (52, 90, 207), dtype=np.uint8)
    proxy = np.broadcast_to(np.arange(64, dtype=np.uint8)[:, None, None], proposal.shape).copy()
    for scale in CASCADE_SCALES:
        np.testing.assert_array_equal(cascade_guide(proposal, proxy, 8, scale), proxy)


def test_coarser_guidance_preserves_less_sub_block_contrast():
    proposal = np.full((64, 64, 3), 128, dtype=np.uint8)
    proposal[:, 3::8] = 54
    proposal[:, 4::8] = 202
    proxy = np.full_like(proposal, 128)
    guides = [cascade_guide(proposal, proxy, 8, scale) for scale in CASCADE_SCALES]
    contrast = [np.ptp(guide[16:48, 16:48, 0]) for guide in guides]
    assert contrast[0] > contrast[1] > contrast[2]
    with pytest.raises(ValueError, match="divisible"):
        cascade_guide(proposal, proxy, 7, CASCADE_SCALES[0])


def test_cascade_regions_follow_the_landmark_frame_and_keep_distinct_cores():
    marks = np.full((98, 2), (32., 26.))
    marks[60:68] = (24., 20.)
    marks[68:76] = (40., 20.)
    marks[16] = (32., 44.)
    masks = cascade_regions(marks, (64, 64))
    assert masks["eyes"][20, 32] == 1 and masks["lower"][20, 32] == 0
    assert masks["eyes"][36, 32] == 0 and masks["lower"][36, 32] == 1
    assert np.all(masks["both"] >= np.maximum(masks["eyes"], masks["lower"]))
    shifted = cascade_regions(marks + [4, 5], (64, 64))
    turned = cascade_regions(np.column_stack((marks[:, 1], 63. - marks[:, 0])), (64, 64))
    for part in masks:
        np.testing.assert_array_equal(shifted[part][9:58, 8:58], masks[part][4:53, 4:54])
        np.testing.assert_allclose(turned[part], np.rot90(masks[part]), atol=1.e-6)


def test_partial_block_guide_edit_keeps_unedited_pixels_and_exact_observation():
    camera = BlockMeanCamera(4)
    base = np.tile(np.array([32, 96, 160, 224], dtype=np.uint8)[None, :, None], (4, 1, 3))
    alternate = base[:, ::-1].copy()
    raw = camera.forward(base)
    np.testing.assert_array_equal(camera.forward(alternate), raw)
    weights = np.zeros((4, 4), dtype=np.float32)
    weights[:, :2] = [.55, 1.]
    mixed = mix_regional_replay(camera, raw, base, alternate, weights)
    np.testing.assert_array_equal(mixed[weights == 0], base[weights == 0])
    np.testing.assert_array_equal(camera.forward(mixed), raw)
    assert np.any(mixed[weights > 0] != base[weights > 0])
