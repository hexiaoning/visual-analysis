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


def paired_proposals(image, psf, inverse, one, modes, amplitude, *, anchor=None):
    """Yield named, unrounded proposals for subsequent physical replay.

    The fitted PSF and optional RGB8 anchor must come from the input blur.
    Amplitude is a training-set estimate of the gap RMS in 8-bit code units.
    No label of the test portrait participates in proposal generation.
    """
    from portrait_ordered_inverse import features

    start, x = features(image, psf)
    if not np.isscalar(amplitude) or not np.isfinite(amplitude) or amplitude < 0.:
        raise ValueError("Expected a finite nonnegative gap")
    k = x.shape[-1]

    def coefficients(value, width):
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (k, width) or not np.isfinite(value).all():
            raise ValueError("Unexpected coefficient table")
        return value

    inverse = coefficients(inverse, 2)
    one = coefficients(one, 1)
    modes = coefficients(modes, 4)
    if anchor is None:
        center = (start[..., None] + x @ inverse).clip(0., 255.).mean(axis=-1)
        levels, wide, narrow = (.25, .5, .75, 1.), 1., .64
        yield 'center', center.copy()
    else:
        center = np.asarray(anchor)
        if center.shape != start.shape or center.dtype != np.uint8:
            raise ValueError("Expected a matching RGB8 anchor")
        center = center.copy()
        levels, wide, narrow = (.125, .25, .5, 1.), .64, .25

    # The single direction shares a denominator across four amplitudes.
    # The four distinct directions each have their own normalization.
    for name, fields, scale in (('one', (x @ one) * np.array(levels), wide),
                                ('modes', x @ modes, narrow)):
        unit = fields[..., -1:] if name == 'one' else fields
        rms = np.sqrt(np.mean(unit**2, axis=(0, 1, 2))).clip(1.e-9)
        changes = .5 * amplitude * scale * fields / rms
        for index in range(4):
            for sign in (-1, 1):
                yield f'{name}/{index}/{sign}', center + sign * changes[..., index]
