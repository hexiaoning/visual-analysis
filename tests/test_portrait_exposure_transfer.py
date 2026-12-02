from fractions import Fraction

import numpy as np
import pytest

from portrait_exposure_transfer import transfer_exposure
from portrait_preimage import BlockMeanCamera


def test_transfer_preserves_valid_linear_capture_colors_and_fine_detail():
    proposal = np.array([[[28, 63, 112], [42, 49, 56]],
                         [[70, 84, 91], [77, 98, 147]]], dtype=np.uint8)
    observation = BlockMeanCamera(2).forward(proposal)
    destination = BlockMeanCamera(2, Fraction(7, 8))
    transferred = transfer_exposure(destination, observation, proposal, 1)
    np.testing.assert_array_equal(transferred, proposal // 7 * 8)
    np.testing.assert_array_equal(destination.forward(transferred), observation)
    np.testing.assert_array_equal(transfer_exposure(BlockMeanCamera(2), observation, proposal, 1),
                                  proposal)


def test_transfer_still_replays_when_rescaling_clips_a_channel():
    proposal = np.array([[[240, 100, 35], [241, 110, 55]],
                         [[80, 120, 15], [79, 90, 43]]], dtype=np.uint8)
    observation = BlockMeanCamera(2).forward(proposal)
    destination = BlockMeanCamera(2, Fraction(7, 8))
    transferred = transfer_exposure(destination, observation, proposal, 1)
    np.testing.assert_array_equal(destination.forward(transferred), observation)
    assert np.max(transferred[..., 0]) == 255
    with pytest.raises(ValueError, match="positive rational"):
        transfer_exposure(destination, observation, proposal, 0)
