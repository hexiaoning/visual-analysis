"""Find coupled source changes that are visible but weakly observed by a camera."""

import numpy as np
from scipy.linalg import eigh


def joint_observation_modes(source, visible, measured, *, ridge, limit):
    """Return orthogonal generalized modes in source-coefficient coordinates.

    Rows correspond to the same input directions in the native image, a
    visible feature space and the camera response. The denominator penalizes
    observable change and the native magnitude of the reconstructed direction.
    """
    matrices = tuple(np.asarray(values, dtype=np.float64)
                     for values in (source, visible, measured))
    if (any(values.ndim != 2 or not all(values.shape)
            or not np.isfinite(values).all() for values in matrices)
            or len({len(values) for values in matrices}) != 1
            or not np.isfinite(ridge) or ridge <= 0
            or not isinstance(limit, int) or not 1 <= limit <= len(matrices[0])):
        raise ValueError("Expected aligned finite feature rows and a positive ridge and limit")
    native, appearance, sensor = matrices
    benefit = appearance @ appearance.T
    cost = sensor @ sensor.T + ridge * (native @ native.T)
    slack = max(float(np.max(np.diag(cost))), 1.) * 1.e-10
    cost += np.eye(len(cost)) * slack
    values, vectors = eigh(benefit, cost, subset_by_index=(len(cost) - limit, len(cost) - 1))
    return vectors.T[::-1].copy(), np.maximum(values[::-1], 0.)
