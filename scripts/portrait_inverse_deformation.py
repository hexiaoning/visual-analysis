"""Invert a boundary-fixed source deformation with a checked contraction bound."""

import numpy as np


def stretch_bound(field):
    """Return a Lipschitz upper bound for the bilinear field in the maximum norm."""
    horizontal = np.max(np.abs(np.diff(field, axis=1)), axis=(0, 1))
    vertical = np.max(np.abs(np.diff(field, axis=0)), axis=(0, 1))
    return float(np.max(horizontal + vertical))


def _sample(field, position):
    h, w = field.shape[:2]
    x = np.clip(position[..., 0], 0, w - 1)
    y = np.clip(position[..., 1], 0, h - 1)
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = (x - x0)[..., None], (y - y0)[..., None]
    top = (1 - dx)*field[y0, x0] + dx*field[y0, x1]
    bottom = (1 - dx)*field[y1, x0] + dx*field[y1, x1]
    return (1 - dy)*top + dy*bottom


def inverse_displacement(field, *, tolerance=1.e-5, iterations=96):
    """Recover the inverse displacement of x -> x + field(x) on the same grid."""
    field = np.asarray(field, dtype=np.float64)
    if (field.ndim != 3 or field.shape[-1] != 2 or min(field.shape[:2]) < 2
            or not np.isfinite(field).all()
            or np.any(field[[0, -1]]) or np.any(field[:, [0, -1]])
            or not np.isfinite(tolerance) or tolerance <= 0
            or not isinstance(iterations, int) or iterations < 1):
        raise ValueError("Expected a finite, boundary-fixed deformation and valid solver limits")
    contractivity = stretch_bound(field)
    if contractivity >= 1.:
        raise ValueError("The bilinear deformation must be contractive")
    grid = np.indices(field.shape[:2], dtype=np.float64)[::-1].transpose(1, 2, 0)
    estimate = grid.copy()
    for _ in range(iterations):
        residual = estimate + _sample(field, estimate) - grid
        closure = float(np.max(np.abs(residual)))
        if closure <= tolerance:
            return estimate - grid, closure, contractivity
        estimate -= residual
    raise ArithmeticError("Could not verify the inverse deformation within the iteration budget")
