"""Learn matching feature spaces from aligned blurred and clear portrait pairs."""

from numbers import Integral

import numpy as np


def _whiten(centered, penalty):
    scale = np.maximum(centered.std(axis=0), 1.e-4)
    normalized = centered/scale
    covariance = normalized.T @ normalized / len(normalized)
    covariance.flat[::len(covariance)+1] += penalty
    eigenvalues, vectors = np.linalg.eigh(covariance)
    inverse_root = (vectors/np.sqrt(eigenvalues)) @ vectors.T
    return inverse_root/scale[:, None]


def fit_paired_projection(blurred, clear, *, penalty, dimensions):
    """Fit two regularized CCA projections and weight the shared components.

    Each row is one aligned pair. The two sides may use different descriptors.
    The result contains a mean and projection for each side, plus the selected
    canonical correlations. No gallery identities are needed for fitting.
    """
    x = np.asarray(blurred, dtype=np.float64)
    y = np.asarray(clear, dtype=np.float64)
    if (x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or len(x) < 2 or len(x) != len(y)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(penalty) or penalty <= 0
            or isinstance(dimensions, (bool, np.bool_)) or not isinstance(dimensions, Integral)
            or not 1 <= dimensions <= min(x.shape[1], y.shape[1])):
        raise ValueError("Expected finite paired features, a positive penalty, and valid output dimensions")
    mean_x = x.mean(axis=0)
    mean_y = y.mean(axis=0)
    x = x - mean_x
    y = y - mean_y
    whiten_x = _whiten(x, penalty)
    whiten_y = _whiten(y, penalty)
    across = (x @ whiten_x).T @ (y @ whiten_y) / len(x)
    left, shared, right = np.linalg.svd(across, full_matrices=False)
    shared = shared[:dimensions]
    weight = np.sqrt(shared)
    return (mean_x.astype(np.float32), ((whiten_x @ left[:, :dimensions])*weight).astype(np.float32),
            mean_y.astype(np.float32), ((whiten_y @ right[:dimensions].T)*weight).astype(np.float32),
            shared.astype(np.float32))


def paired_codes(features, mean, projection):
    """Project either side of a fitted metric into unit-length comparison codes."""
    rows = np.asarray(features, dtype=np.float32)
    center = np.asarray(mean, dtype=np.float32)
    basis = np.asarray(projection, dtype=np.float32)
    if (rows.ndim != 2 or basis.ndim != 2 or center.shape != (rows.shape[1],)
            or basis.shape[0] != rows.shape[1] or not basis.shape[1]
            or not all(np.isfinite(a).all() for a in (rows, center, basis))):
        raise ValueError("Expected finite feature rows with matching paired projection")
    codes = (rows-center)@basis
    return codes / np.maximum(np.linalg.norm(codes, axis=1, keepdims=True), 1.e-8)
