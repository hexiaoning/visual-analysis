"""Refine a clear-image proposal against a camera and a spatially weighted prior."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


def refine_inverse(prior, raw, forward, adjoint, penalty, smoothness, iterations=60):
    """Solve a quadratic correction using the actual optical operator and its adjoint."""
    image = np.asarray(prior, dtype=np.float64)
    observation = np.asarray(raw, dtype=np.float64)
    weight = np.broadcast_to(np.asarray(penalty, dtype=np.float64), image.shape)
    if (image.ndim != 3 or image.shape != observation.shape or image.shape[-1] != 3
            or min(image.shape[:2]) < 2 or not np.isfinite(image).all()
            or not np.isfinite(observation).all() or not np.isfinite(weight).all()
            or np.any(weight <= 0) or not np.isfinite(smoothness)
            or smoothness < 0 or iterations < 1):
        raise ValueError("Expected finite native three-channel images and positive prior weights")
    if smoothness:
        gray = observation @ np.array([.114, .587, .299])
        vertical = smoothness/(1 + 40*np.abs(np.diff(gray, axis=0)))
        horizontal = smoothness/(1 + 40*np.abs(np.diff(gray, axis=1)))

    def normal(vector):
        field = vector.reshape(image.shape)
        result = adjoint(forward(field)) + weight*field
        if smoothness:
            v = vertical[..., None]*(field[1:]-field[:-1])
            h = horizontal[..., None]*(field[:, 1:]-field[:, :-1])
            result[:-1] -= v
            result[1:] += v
            result[:, :-1] -= h
            result[:, 1:] += h
        return result.ravel()

    rhs = adjoint(observation-forward(image)).ravel()
    op = LinearOperator((image.size, image.size), matvec=normal, dtype=np.float64)
    correction, status = cg(op, rhs, rtol=1e-5, maxiter=iterations)
    if status < 0 or not np.isfinite(correction).all():
        raise ArithmeticError("The camera correction did not yield a finite iterate")
    return image + correction.reshape(image.shape), status == 0
