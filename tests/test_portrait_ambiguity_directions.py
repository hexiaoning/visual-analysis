import numpy as np
import pytest

from portrait_ambiguity_directions import ambiguity_directions, restrict_observation_motion


def test_weak_motion_is_sorted_and_missing_channels_do_not_constrain_it():
    jacobian = np.array([[2., 0.], [0., 1.], [0., 100.]])
    directions, slopes = ambiguity_directions(jacobian, [1., 1., 0.])
    np.testing.assert_array_equal(directions, [[0., 1.], [1., 0.]])
    np.testing.assert_allclose(slopes, [1. / np.sqrt(2.), np.sqrt(2.)])


def test_refitting_exposure_can_cancel_a_coupled_motion():
    jacobian = np.array([[1., 0.], [0., 1.], [1., 1.], [2., 0.]])
    exposure = jacobian.sum(axis=1, keepdims=True)
    axes, slopes = ambiguity_directions(jacobian, [1., 2., 1., 1.], nuisance=exposure)
    np.testing.assert_allclose(np.abs(axes[0]), np.sqrt(.5))
    assert slopes[0] < 1.e-7
    np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1.e-12)
    assert slopes[1] > .1


def test_invalid_observation_weights_are_rejected():
    with pytest.raises(ValueError, match="weights"):
        ambiguity_directions(np.eye(2), [0., 0.])
    with pytest.raises(ValueError, match="same rows"):
        ambiguity_directions(np.eye(2), [1., 1.], nuisance=np.ones((3, 1)))


def test_projection_preserves_motion_in_the_unobservable_direction():
    basis = np.array([[.6, .8], [-.8, .6]])
    desired = np.array([3., 4.]) @ basis
    limited = restrict_observation_motion(basis, [0., 2.], desired, maximum_response=2.)
    np.testing.assert_allclose(basis @ limited, [3., 1.])
    exact = restrict_observation_motion(basis, [0., 2.], desired, maximum_response=0.)
    np.testing.assert_allclose(basis @ exact, [3., 0.], atol=1.e-12)


def test_response_constraint_keeps_feasible_changes_and_rejects_invalid_basis():
    desired = np.array([1., 2.])
    result = restrict_observation_motion(np.eye(2), [1., 2.], desired, maximum_response=5.)
    np.testing.assert_array_equal(result, desired)
    with pytest.raises(ValueError, match="orthonormal"):
        restrict_observation_motion(np.ones((2, 2)), [1., 1.], desired, maximum_response=1.)
