"""Competitive fitting of whole-image residual directions from paired observations."""
import numpy as np


def directional_moments(features, first, second, stride=1):
    """Return a normalized quadratic cost for signed prediction of a source gap."""
    x = np.asarray(features)
    if (x.ndim != 4 or not x.size or not isinstance(stride, int)
            or not 1 <= stride <= min(x.shape[:2])):
        raise ValueError("Expected a nonempty feature grid and valid stride")
    if np.shape(first) != x.shape[:3] or np.shape(second) != x.shape[:3]:
        raise ValueError("Both references must match the feature grid")
    gap = np.asarray(second, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(gap).all():
        raise ValueError("Invalid features or pair")
    a = x[::stride, ::stride].reshape(-1, x.shape[-1]).astype(np.float64)
    y = gap[::stride, ::stride].ravel()
    energy = max(float(y @ y), len(y))
    return a.T @ a / energy, a.T @ y / energy


def fit_directions(moments, count, *, ridge=.001, steps=10):
    """Jointly fit signed experts; each portrait assigns all pixels together.

    Coefficients minimize the per-image normalized squared gap residual,
    allowing orientation reversal. Seed modes with orthogonal axes of
    the training correlations in whitened feature coordinates.
    """
    data = list(moments)
    if (not data or not isinstance(count, int) or not 1 <= count <= len(data)
            or not isinstance(steps, int) or steps < 1 or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid fit parameters")
    g, c = (np.stack(a).astype(np.float64) for a in zip(*data, strict=True))
    if (c.ndim != 2 or not c.size or g.shape != (len(data), c.shape[1], c.shape[1])
            or not np.isfinite(g).all() or not np.isfinite(c).all()):
        raise ValueError("Invalid directional moments")
    if count > c.shape[1]:
        raise ValueError("Cannot seed more axes than feature dimensions")
    penalty = ridge * np.diag(g.mean(axis=0).diagonal().clip(1.e-8))
    precision = g.mean(axis=0) + penalty
    # Choose diverse seeds in the shared, whitened feature space.
    root = np.linalg.cholesky(precision)
    z = np.linalg.solve(root, c.T).T
    _, _, basis = np.linalg.svd(z, full_matrices=False)
    directions = []
    for mode in range(count):
        seed = basis[mode]
        assignments = np.sign(z @ seed)
        directions.append(np.linalg.solve(precision, (assignments @ c) / len(data)))
    weights = np.stack(directions, axis=1)
    for _ in range(steps):
        cross = c @ weights
        costs = np.einsum('if,nif->nf', weights, g @ weights) - 2. * np.abs(cross)
        choice = np.argmin(costs, axis=1)
        previous = weights.copy()
        for j in range(count):
            take = choice == j
            if take.any():
                lhs = g[take].mean(axis=0) + penalty
                signs = np.where(cross[take, j] >= 0., 1., -1.)
                weights[:, j] = np.linalg.solve(lhs, (signs @ c[take]) / len(signs))
        if np.array_equal(weights, previous):
            break
    return weights
