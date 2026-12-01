"""Find coupled portrait motions that weakly affect the observed raster."""

import numpy as np


def ambiguity_directions(derivatives, weights, *, nuisance=None):
    """Return unit directions and sensor RMS slopes in increasing order.

    Rows are observable sensor channels and columns are geometric parameters.
    Optional nuisance columns describe changes, such as exposure, that may be
    refitted after moving the geometry.
    """
    changes = np.asarray(derivatives, dtype=np.float64)
    confidence = np.asarray(weights, dtype=np.float64)
    if (changes.ndim != 2 or not changes.size or confidence.shape != (len(changes),)
            or not np.isfinite(changes).all() or not np.isfinite(confidence).all()
            or np.any(confidence < 0) or not np.any(confidence > 0)):
        raise ValueError("Expected finite observation derivatives and nonnegative weights")

    normalized = confidence / confidence.max()
    scale = np.sqrt(normalized / normalized.sum())[:, None]
    visible = changes * scale
    if nuisance is not None:
        removable = np.asarray(nuisance, dtype=np.float64)
        if removable.ndim != 2 or removable.shape[0] != len(changes) or not np.isfinite(removable).all():
            raise ValueError("Nuisance changes must share the same rows as the observation")
        removable = removable * scale
        visible -= removable @ np.linalg.lstsq(removable, visible, rcond=None)[0]

    eigenvalues, directions = np.linalg.eigh(visible.T @ visible)
    directions = directions.T
    pivot = directions[np.arange(len(directions)), np.argmax(np.abs(directions), axis=1)]
    directions *= np.where(pivot < 0., -1., 1.)[:, None]
    return directions, np.sqrt(np.maximum(eigenvalues, 0.))


def restrict_observation_motion(directions, slopes, requested, *, maximum_response):
    """Project a geometry change onto the ellipsoid of affordable responses."""
    basis = np.asarray(directions, dtype=np.float64)
    rates = np.asarray(slopes, dtype=np.float64)
    desired = np.asarray(requested, dtype=np.float64)
    if (desired.ndim != 1 or not desired.size or rates.shape != desired.shape
            or basis.shape != (desired.size, desired.size) or not np.isfinite(basis).all()
            or not np.isfinite(rates).all() or not np.isfinite(desired).all() or np.any(rates < 0.)
            or not np.isfinite(maximum_response) or maximum_response < 0.
            or not np.allclose(basis @ basis.T, np.eye(len(basis)), rtol=1.e-8, atol=1.e-8)):
        raise ValueError("Expected an orthonormal basis, nonnegative slopes and a finite response budget")

    coefficients = basis @ desired
    initial_response = np.linalg.norm(rates * coefficients)
    if initial_response <= maximum_response:
        return desired.copy()
    if maximum_response == 0.:
        return (coefficients * (rates == 0.)) @ basis

    # Orthogonal coordinates make the constrained projection a scalar solve.
    # Scale the constraint so the largest squared rate is one.
    rate_scale = rates.max()
    rate = rates / rate_scale
    squared = np.square(rate)
    response = rate * coefficients
    limit = maximum_response / rate_scale
    low, high = 0., 1.
    while np.linalg.norm(response / (1. + high * squared)) > limit:
        high *= 2.
    for _ in range(60):
        middle = (low + high) * .5
        if np.linalg.norm(response / (1. + middle * squared)) > limit:
            low = middle
        else:
            high = middle
    return (coefficients / (1. + high * squared)) @ basis
