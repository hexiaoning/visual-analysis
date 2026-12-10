"""Predict a common source midpoint and signed appearance alternatives from observed pairs."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def squared_distances(queries, training):
    return np.maximum(0., np.sum(queries**2, axis=1)[:, None] +
                      np.sum(training**2, axis=1)[None, :] - 2 * queries @ training.T)


def fit_midpoint(features, targets, bandwidth, ridge):
    """Fit the common half-sum target with a kernel ridge predictor."""
    training = np.asarray(features, dtype=np.float64)
    values = np.asarray(targets, dtype=np.float64)
    if (training.ndim != 2 or values.ndim != 2 or len(training) != len(values)
            or not training.size or not values.size or not np.isfinite(training).all()
            or not np.isfinite(values).all() or not np.isfinite(bandwidth)
            or not np.isfinite(ridge) or bandwidth <= 0 or ridge <= 0):
        raise ValueError("Expected finite feature rows, paired targets and positive parameters")
    center = values.mean(axis=0)
    gram = np.exp(-squared_distances(training, training) / bandwidth)
    gram[np.diag_indices_from(gram)] += ridge
    return center, cho_solve(cho_factor(gram), values - center)


def midpoint_prediction(queries, training, center, coefficients, bandwidth):
    return center + np.exp(-squared_distances(queries, training) / bandwidth) @ coefficients


def _contrast_covariance(half_differences, weights, count):
    effects = np.asarray(half_differences, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if (effects.ndim != 2 or mass.shape != (len(effects),) or not effects.size
            or not isinstance(count, int) or not 1 <= count <= effects.shape[1]
            or not np.isfinite(effects).all() or not np.isfinite(mass).all()
            or np.any(mass < 0) or mass.sum() <= 0):
        raise ValueError("Expected finite paired contrasts and nonnegative sample weights")
    return effects.T @ (effects * (mass / mass.sum())[:, None])


def _signed_modes(moment, count):
    strengths, basis = np.linalg.eigh(moment)
    vectors = basis[:, -count:][:, ::-1].T.copy()
    # Pin the arbitrary eigenvector sign to the largest coefficient. Both
    # signs are emitted anyway, but a codebook address should stay stable.
    pivots = np.argmax(np.abs(vectors), axis=1)
    vectors *= np.where(vectors[np.arange(count), pivots] < 0, -1., 1.)[:, None]
    return vectors * np.sqrt(np.maximum(strengths[-count:][::-1], 0.))[:, None]


def paired_directions(half_differences, weights, count):
    """Use a weighted second moment of pairs, so swapping each pair has no effect."""
    return _signed_modes(_contrast_covariance(half_differences, weights, count), count)


def camera_conditioned_directions(half_differences, weights, response, noise, count):
    """Shrink paired source uncertainty by a known linear camera in the same basis.

    The response has one row per observed sample after optional weighting. A
    square-root update remains valid for a rank-deficient ambiguity prior.
    """
    prior = _contrast_covariance(half_differences, weights, count)
    matrix = np.asarray(response, dtype=np.float64)
    if (matrix.ndim != 2 or matrix.shape[1] != len(prior) or not matrix.shape[0]
            or not np.isfinite(matrix).all() or not np.isfinite(noise) or noise <= 0):
        raise ValueError("Expected a finite camera response and positive sensor uncertainty")
    values, basis = np.linalg.eigh(prior)
    root = basis * np.sqrt(np.maximum(values, 0.))
    observed = (matrix @ root) / noise
    precision = np.eye(len(prior)) + observed.T @ observed
    posterior = root @ cho_solve(cho_factor(precision), root.T)
    return _signed_modes(posterior, count)
