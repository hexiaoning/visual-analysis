import numpy as np
import pytest

from portrait_cascade_guide import CASCADE_SCALES, cascade_guide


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
