import math

import numpy as np

from portrait_mouth_search import mouth_resampler, replay_correction_bound
from portrait_preimage import BlockMeanCamera


def test_replay_cost_distributes_the_integer_deficit_across_editable_pixels():
    camera = BlockMeanCamera(2)
    observation = np.full((1, 1, 3), 100, dtype=np.uint8)
    proposal = np.full((2, 2, 3), 101, dtype=np.uint8)
    preserve = np.array([[True, True], [False, False]])
    cost = replay_correction_bound(camera, observation, preserve)
    assert cost(proposal) == 15
    projected = camera.project(observation, proposal, preserve=preserve)
    assert np.square(projected.astype(np.int16) - proposal).sum() == cost(proposal)
    assert cost(projected) == 0
    assert math.isinf(replay_correction_bound(camera, observation, np.ones((2, 2), bool))(proposal))


def test_mouth_resampler_changes_the_mouth_and_keeps_unedited_pixels():
    marks = np.full((98, 2), (32., 34.))
    marks[60:68] = (24., 18.)
    marks[68:76] = (40., 18.)
    marks[16] = (32., 52.)
    marks[76] = (24., 38.)
    marks[82] = (40., 38.)
    pixels = np.broadcast_to(np.arange(64, dtype=np.uint8)[None, :, None], (64, 64, 3)).copy()
    resample, fixed = mouth_resampler(pixels, marks)
    np.testing.assert_array_equal(resample(0., 0., 1., 1.), pixels)
    moved = resample(4., 0., 1., 1.)
    np.testing.assert_array_equal(moved[fixed], pixels[fixed])
    np.testing.assert_array_equal(moved[38, 32], pixels[38, 28])
    assert np.all(fixed[:25])


def test_mouth_bend_moves_the_center_relative_to_the_corners():
    marks = np.full((98, 2), (32., 34.))
    marks[60:68] = (24., 18.)
    marks[68:76] = (40., 18.)
    marks[16] = (32., 52.)
    marks[76] = (24., 38.)
    marks[82] = (40., 38.)
    pixels = np.broadcast_to(np.arange(64, dtype=np.uint8)[:, None, None], (64, 64, 3)).copy()
    resample, fixed = mouth_resampler(pixels, marks)
    moved = resample(0., 0., 1., 1., bend=3.)
    np.testing.assert_array_equal(moved[fixed], pixels[fixed])
    np.testing.assert_array_equal(moved[38, 32], pixels[35, 32])
    np.testing.assert_array_equal(moved[38, (24,40)], pixels[38, (24,40)])
