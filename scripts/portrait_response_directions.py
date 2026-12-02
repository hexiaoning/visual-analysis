"""Use render measurements to find visible portrait edits with weak sensor response."""

import numpy as np


def response_directions(appearance, sensor, *, penalty=0.25):
    """Compare maximum appearance, minimum sensor, and regularized ratio edits.

    Columns of each response matrix must correspond to the same orthonormal
    perturbations of the generator. Returned direction vectors have unit
    coefficient norm, so the routes can be rendered with the same edit size.
    """
    look = np.asarray(appearance, dtype=np.float64)
    camera = np.asarray(sensor, dtype=np.float64)
    if (look.ndim != 2 or camera.ndim != 2 or not look.size or not camera.size
            or look.shape[1] != camera.shape[1] or not np.isfinite(look).all()
            or not np.isfinite(camera).all() or not np.isfinite(penalty) or penalty <= 0.):
        raise ValueError("Expected finite response matrices with matching columns and a positive penalty")

    a = look.T @ look
    b = camera.T @ camera
    energy = max(float(np.trace(b)) / len(b), np.finfo(np.float64).eps)
    factor = np.linalg.cholesky(b + (penalty * energy) * np.eye(len(b)))
    intermediate = np.linalg.solve(factor, a)
    whitened = np.linalg.solve(factor, intermediate.T)
    _, mixed = np.linalg.eigh((whitened + whitened.T) * 0.5)
    _, most = np.linalg.eigh(a)
    _, least = np.linalg.eigh(b)

    choices = {
        "appearance": most[:, -1],
        "sensor": least[:, 0],
        "ratio": np.linalg.solve(factor.T, mixed[:, -1]),
    }
    for key, direction in choices.items():
        normalized = direction / np.linalg.norm(direction)
        if normalized[np.argmax(np.abs(normalized))] < 0.:
            normalized = -normalized
        choices[key] = normalized
    return choices
