import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from portrait_geometry_retrieval import (
    block_means, decoupled_style_directions, edge_mismatch, fit_exposure, fit_forward_exposure,
    linearized_style_step,
    ordinal_edge_mismatch, quantized_replay_error, replay_step_feedback, select_regional_hypotheses,
)
from portrait_preimage import BlockMeanCamera


def test_fixed_gain_replay_error_respects_one_sided_saturation():
    observed = np.array([[[0, 255, 120]]], dtype=np.uint8)
    means = np.array([[[0., 160., 120.]]], dtype=np.float32)
    assert quantized_replay_error(observed, means, np.ones((1, 1)), 2.) == pytest.approx(119.5/np.sqrt(3))


def test_replay_feedback_rejects_a_false_linearized_improvement():
    assert replay_step_feedback(8., 4., 9., 1.) == (False, .5, -.25)
    accepted, radius, agreement = replay_step_feedback(8., 4., 5., .8)
    assert accepted and radius == pytest.approx(1.08) and agreement == .75
    assert replay_step_feedback(8., 9., 7., .15) == (True, .15, None)


@pytest.mark.parametrize("side", [16, 32])
def test_thumbnail_means_match_integer_camera_sums(side):
    source = np.random.default_rng(81).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    camera = BlockMeanCamera(512 // side, Fraction(7, 5))
    expected = camera.blocks(source).sum(axis=1).reshape(side, side, 3)
    np.testing.assert_array_equal(block_means(source, side) * camera.scale**2, expected)


def test_find_exposure_with_clipped_channel():
    source = np.array([[[105, 200, 48], [45, 78, 200]], [[70, 25, 40], [160, 210, 13]]], dtype=np.uint8)
    observed = BlockMeanCamera(1, Fraction(7, 5)).forward(source)
    proposals = np.stack((source, source[::-1]))
    gains, errors = fit_exposure(observed, proposals, np.ones((2, 2)))
    recovered = BlockMeanCamera(1, Fraction(float(gains[0])).limit_denominator(65536))
    assert recovered.contains(observed, source)
    assert observed[0, 0, 1] == 255
    assert errors[0] == pytest.approx(0, abs=.003)
    assert errors[1] > 20


def test_exposure_stays_inside_bounds_when_observation_is_unreachable():
    observed = np.full((1, 1, 3), 240, np.uint8)
    proposal = np.full((1, 1, 1, 3), 100, np.float32)
    gains, error = fit_exposure(observed, proposal, np.ones((1, 1)), min_gain=1., max_gain=1.5)
    assert gains[0] == pytest.approx(1.5, abs=.00001)
    assert error[0] == pytest.approx(89.5, abs=.002)


def test_edge_mismatch_rewards_clipped_replay_with_matching_edge_direction():
    proposals = np.repeat(np.array([[[30, 180, 80]], [[180, 30, 80]]], np.uint8)[..., None], 3, axis=-1)
    observed = np.clip(proposals[0].astype(np.float32) * 2., 0., 255.).astype(np.uint8)
    errors = edge_mismatch(observed, proposals, [2., 2.], np.ones((1, 3)))
    assert errors[0] == pytest.approx(0., abs=1e-6)
    assert errors[1] > 1.


def test_ordinal_score_retains_contrast_order_and_ignores_flat_capture():
    levels = np.array([[22, 20, 110], [30, 75, 40], [90, 160, 132]], np.uint8)
    observed = np.repeat(levels[..., None], 3, axis=-1)
    monotone = np.square(observed.astype(np.float32))/255.
    proposals = np.stack((monotone, 255.-monotone))
    weights = np.ones((3, 3))
    np.testing.assert_allclose(ordinal_edge_mismatch(observed, proposals, weights), [0., 1.], atol=1e-6)
    np.testing.assert_allclose(ordinal_edge_mismatch(np.full_like(observed, 255), proposals, weights), [.5, .5])


def test_forward_exposure_finds_an_interior_exact_replay_with_clipping():
    sharp = np.array([[[0, 37, 212], [64, 110, 238]]], np.uint8)
    observed = BlockMeanCamera(1, Fraction(4, 3)).forward(sharp)
    gains, errors = fit_forward_exposure(observed, sharp[None], np.ones((1, 2)))
    assert errors[0] == pytest.approx(0.)
    camera = BlockMeanCamera(1, Fraction(gains[0]).limit_denominator(65536))
    assert camera.contains(observed, sharp)


def test_forward_exposure_optimizes_sensor_error_for_incompatible_bins():
    raw = np.array([[[14, 91, 255]]], np.uint8)
    means = np.array([[[[5., 140., 190.]]]], np.float32)
    gains, error = fit_forward_exposure(raw, means, np.ones((1, 1)))
    # At the optimum the first and third channels are below their bins,
    # and the middle channel is above its bin.
    expected_gain = (5*13.5 + 140*91.5 + 190*254.5) / (5**2 + 140**2 + 190**2)
    assert gains[0] == pytest.approx(expected_gain)
    assert error[0] > 0.


def test_regional_hypotheses_keep_different_seeds_for_each_route():
    sensor = np.arange(14)
    shape = np.zeros((4, 14))
    shape[:, 0] = 10  # Shared winner reserves only one slot.
    shape[0, [4, 5, 6, 7]] = 1
    shape[1, 13], shape[2, 12], shape[3, 11] = 1, 1, 1
    assert select_regional_hypotheses(sensor, shape) == {
        'sensor': [0, 1, 2, 3], 'whole': [4, 5, 6, 7],
        'eyes': [13], 'nose': [12], 'mouth': [11],
    }


def test_linearized_style_step_combines_edits_within_the_radius():
    means = np.array([[[100., 100., 100.]]])
    raw = np.array([[[105, 95, 100]]], np.uint8)
    changes = (np.eye(3)[:2] * 5).reshape(2, 1, 1, 3)
    step = linearized_style_step(raw, means, changes, np.ones((1, 1)), 1., radius=.75)
    np.testing.assert_allclose(step, [.75, -.75])


def test_linearized_style_step_keeps_already_compatible_saturated_pixels():
    means = np.array([[[200., 50., 25.]]])
    raw = np.array([[[255, 100, 50]]], np.uint8)
    changes = np.eye(3).reshape(3, 1, 1, 3)
    step = linearized_style_step(raw, means, changes, np.ones((1, 1)), 2.)
    np.testing.assert_array_equal(step, np.zeros(3))


def test_linearized_style_step_assigns_uniform_illumination_to_gain():
    means = np.full((1, 1, 3), 100.)
    observed = np.full_like(means, 120, dtype=np.uint8)
    changes = np.array([[[[10., -10., 0.]]]])
    step = linearized_style_step(observed, means, changes, np.ones((1, 1)), 1.,
                                 radius=1., relative_gain_step=.25)
    assert step[0] == pytest.approx(0., abs=1e-7)
    assert .73 < step[1] < .78


def test_decoupled_style_directions_fit_measured_cross_effects():
    directions = np.eye(3)
    response = np.array([[1., .65, .55], [.6, 1., .55], [.55, .6, 1.]])
    composed = decoupled_style_directions(directions, response)
    actual = response @ composed.T
    unwanted = actual - np.diag(np.diag(actual))
    assert np.linalg.norm(unwanted) < .4*np.linalg.norm(response - np.eye(3))
    assert (np.diag(actual) > 0).all()
    np.testing.assert_allclose(np.linalg.norm(composed, axis=1), np.ones(3))


def test_decoupled_style_directions_return_zero_for_flat_response():
    made = decoupled_style_directions(np.eye(2), np.zeros((2, 2)))
    np.testing.assert_array_equal(made, np.zeros((2, 2)))
