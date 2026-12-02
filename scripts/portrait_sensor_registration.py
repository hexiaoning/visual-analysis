"""Fit small smooth portrait displacements using two disjoint sensor-cell folds."""

import numpy as np

from portrait_thumbnail_registration import _sample_bilinear


def _grid(shape):
    y, x = np.indices(shape, dtype=np.float64)
    return x, y


def _features(shape, local):
    x, y = _grid(shape)
    x = np.pi * (x + .5) / shape[1]
    y = np.pi * (y + .5) / shape[0]
    bx, by = np.cos(x), np.cos(y)
    fields = [np.ones(shape), bx, by]
    if local:
        fields += [bx * by, np.cos(2. * x), np.cos(2. * y)]
    return np.stack(fields, axis=-1)


def _tone(predicted, raw, weight):
    mass = weight.sum()
    x = np.sum(weight * predicted) / mass
    y = np.sum(weight * raw) / mass
    centered = predicted - x
    spread = np.sum(weight * centered**2) / mass
    beta = (np.sum(weight * centered * (raw - y)) / mass + .001) / (spread + .001)
    beta = np.clip(beta, .55, 1.8)
    return beta, float(np.clip(y - beta * x, -.25, .25))


def _sample(thumb, field, x, y):
    return _sample_bilinear(thumb[None], x+field[..., 0], y+field[..., 1])[0]


def _bounded(field, limit):
    magnitude = np.linalg.norm(field, axis=-1).max()
    dy, dx = np.gradient(field, axis=(0, 1))
    gradient = np.sqrt(np.square(dx).sum(axis=-1) + np.square(dy).sum(axis=-1)).max()
    return min(1., limit/max(magnitude, 1.e-12), .45/max(gradient, 1.e-12))


def _loss(residual):
    return np.where(np.abs(residual) <= .10, residual**2, .20*np.abs(residual)-.01)


def fit_sensor_registration(observation, draft, weights, *, local, limit=1.0, measured=None):
    """Fit luma-geometry on alternating cells and return fields and held-fold errors.

    Inputs are matching luma rasters in [0, 1]. The vectors point from the
    observation to draft sample coordinates in observation pixels. Brightness
    scale and offset are fitted on each training fold and applied to the other
    fold for validation. Optionally provide a measured(field) function that
    resamples and block-averages the high-resolution draft on that same grid.
    """
    raw = np.asarray(observation, dtype=np.float64)
    source = np.asarray(draft, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (raw.ndim != 2 or min(raw.shape) < 4 or source.shape != raw.shape or weights.shape != raw.shape
            or not all(np.isfinite(z).all() for z in (raw, source, weights))
            or any(np.any((z < 0.) | (z > 1.)) for z in (raw, source)) or np.any(weights < 0.)
            or not np.isfinite(limit) or limit <= 0.):
        raise ValueError("Expected matching finite luma and weight grids with a positive displacement limit")

    x, y = _grid(raw.shape)
    fold = (x.astype(int) + y.astype(int)) % 2 == 0
    basis = _features(raw.shape, local)
    regularizer = np.repeat(np.array([1., 2., 2., 4., 6., 6.])[:basis.shape[-1]], 2) * .00007
    out = []
    for select in (fold, ~fold):
        train = weights * select
        test = weights * ~select
        if not train.any() or not test.any():
            raise ValueError("Expected positive weights on each sensor fold")
        train /= train.sum()
        test /= test.sum()

        def residual(vector):
            displacement = basis @ vector.reshape(-1, 2)
            prediction = (_sample(source, displacement, x, y) if measured is None
                          else measured(displacement))
            alpha, offset = _tone(prediction, raw, train)
            return prediction * alpha + offset - raw, displacement

        def energy(r, codes):
            return np.sum(train*_loss(r)) + np.sum(regularizer*codes**2)

        current = np.zeros(len(regularizer))
        eye = np.eye(len(current))
        initial, _ = residual(current)
        rr = initial
        score = energy(rr, current)
        for _ in range(9):
            shifts = eye*.12
            jac = np.stack([(residual(current+h)[0]-residual(current-h)[0]).ravel()/.24
                            for h in shifts], axis=1)
            robust = (train * np.minimum(1., .10/np.maximum(np.abs(rr), 1.e-12))).ravel()
            wj = jac*robust[:, None]
            hessian = jac.T @ wj + np.diag(regularizer + .0001)
            gradient = wj.T @ rr.ravel() + regularizer*current
            increment = np.linalg.solve(hessian, -gradient)
            best = score
            for step in (1., .5, .25):
                proposed = current + step*increment
                proposed *= _bounded(basis @ proposed.reshape(-1, 2), limit)
                error, _ = residual(proposed)
                value = energy(error, proposed)
                if value < best - 1.e-9:
                    best, rr, selected = value, error, proposed
            if best == score:
                break
            current, score = selected, best
        error, displacement = residual(current)
        out.append({"field":displacement.astype(np.float32), "training_before":float(np.sum(train*_loss(initial))),
                    "training_after":float(np.sum(train*_loss(error))),
                    "held_before":float(np.sum(test*_loss(initial))),"held_after":float(np.sum(test*_loss(error)))})
    return out
