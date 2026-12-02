"""Fit and compose measured responses of StyleGAN synthesis layer groups."""

from numbers import Integral

import numpy as np


def _group_lengths(lengths, total=None):
    parts = tuple(lengths)
    if (not parts or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or v <= 0
                         for v in parts) or (total is not None and sum(parts) != total)):
        raise ValueError("Expected positive group lengths that cover the complete vector")
    return parts


def compose_group_styles(styles, lengths):
    """Broadcast each style row to its consecutive group of synthesis layers."""
    values = np.asarray(styles, dtype=np.float32)
    parts = _group_lengths(lengths)
    if (values.ndim != 3 or values.shape[1] != len(parts) or not values.size
            or not np.isfinite(values).all()):
        raise ValueError("Expected a finite batch containing one style vector per layer group")
    return np.repeat(values, parts, axis=1)


def fit_layer_response(differences, measured, style_coordinates, feature_lengths, *, penalty=None):
    """Fit the feature response of one layer swap from paired full and partial swaps.

    Each feature group gets one bounded transfer factor. With a positive
    penalty, a ridge fit also transfers a residual from the style displacement.
    Both terms vanish when the donor equals the anchor.
    """
    whole = np.asarray(differences, dtype=np.float64)
    change = np.asarray(measured, dtype=np.float64)
    positions = np.asarray(style_coordinates, dtype=np.float64)
    if (whole.ndim != 2 or not whole.size or change.shape != whole.shape or positions.ndim != 2
            or len(positions) != len(whole) or not positions.size
            or not all(np.isfinite(a).all() for a in (whole, change, positions))
            or (penalty is not None and (not np.isfinite(penalty) or penalty <= 0.))):
        raise ValueError("Expected paired finite response matrices and a positive ridge penalty")
    groups = _group_lengths(feature_lengths, whole.shape[1])
    factors = []
    begin = 0
    for length in groups:
        end = begin + length
        shape = whole[:, begin:end]
        response = change[:, begin:end]
        scale = (shape * response).sum() / max(1.e-12, float(np.square(shape).sum()))
        factors.append(float(np.clip(scale, -.5, 1.5)))
        begin = end
    transfer = np.repeat(factors, groups)
    weights = np.zeros((positions.shape[1], whole.shape[1]), dtype=np.float64)
    if penalty is not None:
        scale = np.maximum(positions.std(axis=0), 1.e-4)
        standardized = positions / scale
        residual = change - whole * transfer
        covariance = standardized.T @ standardized / len(whole)
        covariance.flat[::len(covariance)+1] += penalty
        weights = np.linalg.solve(covariance, standardized.T @ residual / len(whole)) / scale[:, None]
    return transfer.astype(np.float32), weights.astype(np.float32)


def predict_layer_response(differences, style_coordinates, factors, weights):
    """Evaluate a calibrated group response without access to the clear target."""
    whole, locations, transfer, coefficients = (
        np.asarray(value, dtype=np.float32) for value in (differences, style_coordinates, factors, weights))
    if (whole.ndim != 2 or not whole.size or locations.ndim != 2 or not locations.size
            or len(whole) != len(locations) or transfer.shape != whole.shape[1:]
            or coefficients.shape != (locations.shape[1], whole.shape[1])
            or not all(np.isfinite(value).all() for value in (whole, locations, transfer, coefficients))):
        raise ValueError("Expected matched response and style rows with one fitted transfer")
    return whole * transfer + locations @ coefficients
