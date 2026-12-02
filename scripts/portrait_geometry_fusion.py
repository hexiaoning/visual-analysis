"""Calibrate a geometry blend from paired noisy and clear portrait landmarks."""

from math import ceil

import numpy as np


LANDMARK_GROUPS = (
    tuple(range(33)),
    tuple(range(33, 51)),
    tuple(range(51, 60)),
    (*range(60, 68), 96),
    (*range(68, 76), 97),
    tuple(range(76, 96)),
)


def _paired_geometry(learned, detected, visibility):
    left = np.asarray(learned, dtype=np.float64)
    right = np.asarray(detected, dtype=np.float64)
    visible = np.asarray(visibility, dtype=np.float64)
    if (left.ndim != 3 or left.shape[1:] != (98, 2) or not len(left) or right.shape != left.shape
            or visible.shape != (len(left),) or not np.isfinite(left).all() or not np.isfinite(right).all()
            or not np.isfinite(visible).all() or np.any(visible < 0.) or np.any(visible > 1.)):
        raise ValueError('Expected paired batches of finite 98-point landmarks and visibility in [0, 1]')
    return left, right, np.column_stack((1. - visible, visible))


def fit_landmark_fusion(learned, detected, truth, visibility, *, prior, shrinkage=.12):
    """Estimate separate direct-detection weights for facial regions and visibility."""
    left, right, conditions = _paired_geometry(learned, detected, visibility)
    labels = np.asarray(truth, dtype=np.float64)
    if (labels.shape != left.shape or not np.isfinite(labels).all() or not np.isfinite(prior)
            or not 0. <= prior <= 1. or not np.isfinite(shrinkage) or shrinkage <= 0.):
        raise ValueError('Expected finite landmark labels, a unit-interval prior, and positive shrinkage')
    difference = right - left
    target_change = labels - left
    coefficients = np.empty((2, 98), dtype=np.float64)
    for region in LANDMARK_GROUPS:
        direction = difference[:, region, :]
        capacity = np.square(direction).sum(axis=(1, 2))
        objective = (direction * target_change[:, region, :]).sum(axis=(1, 2))
        penalty = shrinkage * max(1., .5 * float(capacity.sum()))
        normal = conditions.T @ (conditions * capacity[:, None]) + np.eye(2) * penalty
        right_side = conditions.T @ objective + penalty * prior
        coefficients[:, region] = np.clip(np.linalg.solve(normal, right_side), 0., 1.)[:, None]
    return coefficients.astype(np.float32)


def fuse_portrait_landmarks(learned, detected, visibility, coefficients):
    """Combine two landmark estimates with calibration fixed before inference."""
    left, right, conditions = _paired_geometry(learned, detected, visibility)
    weights = np.asarray(coefficients, dtype=np.float64)
    if (weights.shape != (2, 98) or not np.isfinite(weights).all()
            or np.any(weights < 0.) or np.any(weights > 1.)):
        raise ValueError('Expected two rows of finite region weights in [0, 1]')
    mixture = conditions @ weights
    return (left + (right - left) * mixture[..., None]).astype(np.float32)


def calibrate_joint_radius(errors, scales, *, coverage):
    """Calibrate a common multiplier using one maximum part error per photo.

    Errors from an independent calibration split give marginal simultaneous
    coverage of the listed parts under exchangeability. A requested level
    above the finite rank resolution returns an unbounded radius.
    """
    measured = np.asarray(errors, dtype=np.float64)
    expected = np.asarray(scales, dtype=np.float64)
    if (measured.ndim != 2 or not measured.size
            or expected.shape not in (measured.shape, measured.shape[1:])
            or not np.isfinite(measured).all() or (measured < 0.).any()
            or not np.isfinite(expected).all() or (expected <= 0.).any()
            or not np.isfinite(coverage) or not 0. < coverage < 1.):
        raise ValueError("Expected nonnegative part errors, positive scales and coverage between zero and one")
    order = ceil((len(measured) + 1) * coverage)
    if order > len(measured):
        return float("inf")
    scores = (measured / expected).max(axis=1)
    return float(np.partition(scores, order - 1)[order - 1])
