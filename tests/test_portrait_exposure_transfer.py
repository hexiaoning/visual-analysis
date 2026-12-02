from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from portrait_exposure_transfer import transfer_exposure, transfer_exposure_minimum_edit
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


def test_minimum_edit_matches_an_integer_oracle_near_black_and_saturation():
    camera = BlockMeanCamera(2)
    image = np.array([[[0, 12, 246], [4, 14, 192]], [[2, 13, 234], [7, 14, 253]]], dtype=np.uint8)
    observation = np.array([[[2, 3, 252]]], dtype=np.uint8)
    source_gain = Fraction(7, 6)
    candidate = transfer_exposure_minimum_edit(camera, observation, image, source_gain)
    lower, upper = camera.bounds(observation)
    assert camera.contains(observation, candidate)
    for index, sensed in enumerate(observation.ravel()):
        complement = sensed > 127
        bound = (1020 - int(lower.ravel()[index])) if complement else int(upper.ravel()[index])
        choices = (
            np.array(outcome) for outcome in product(range(bound + 1), repeat=4)
            if sum(outcome) <= bound
        )
        fixed = image[..., index].ravel().astype(np.int64)

        def error(values):
            return np.square(6 * values - 7 * fixed).sum()

        best = min(
            error(values) for x in choices
            for values in (255 - x if complement else x,)
            if lower.ravel()[index] <= values.sum() <= upper.ravel()[index]
        )
        assert error(candidate[..., index].ravel().astype(np.int64)) == best


def test_equal_exposure_preserves_an_exact_anchor():
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    camera = BlockMeanCamera(2, Fraction(5, 8))
    np.testing.assert_array_equal(
        transfer_exposure_minimum_edit(camera, camera.forward(image), image, camera.gain), image)
