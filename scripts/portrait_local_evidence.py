"""Score local appearance before an exact-replay projection can hide mismatches."""

import numpy as np


def heldout_color_edges(observation, thumbnails, support, context):
    """Fit bounded per-channel exposure on one fold and score the other fold.

    The folds alternate 2x2 tiles. Each signed edge tested has both endpoints
    in the held-out fold. Returned columns are color and signed edge errors.
    """
    raw = np.asarray(observation, dtype=np.float64)
    bank = np.asarray(thumbnails, dtype=np.float64)
    support, context = np.asarray(support, np.float64), np.asarray(context, np.float64)
    if (raw.ndim != 3 or raw.shape[-1] != 3 or min(raw.shape[:2]) < 4
            or bank.ndim != 4 or not len(bank) or bank.shape[1:] != raw.shape
            or not np.isfinite(raw).all() or not np.isfinite(bank).all()
            or raw.min() < 0 or raw.max() > 255 or bank.min() < 0 or bank.max() > 255
            or support.shape != raw.shape[:2] or context.shape != support.shape
            or not np.isfinite(support).all() or not np.isfinite(context).all()
            or support.min() < 0 or context.min() < 0 or support.max() <= 0 or context.max() <= 0):
        raise ValueError("Expected matching finite BGR thumbnails and nonnegative spatial weights")

    y, x = np.indices(support.shape)
    partitions = (x // 2 + y // 2) % 2 == 0
    reliable = (raw > 4) & (raw < 251)
    color_error = np.zeros(len(bank), np.float64)
    edge_error = np.zeros_like(color_error)
    color_volume = edge_volume = 0.
    for heldout in (partitions, ~partitions):
        fit = (context * ~heldout)[..., None] * reliable
        mass = np.maximum(fit.sum(axis=(0, 1)), 1.e-12)
        xmean = (bank * fit).sum(axis=(1, 2)) / mass
        ymean = (raw * fit).sum(axis=(0, 1)) / mass
        left = bank - xmean[:, None, None, :]
        right = raw - ymean
        variance = (np.square(left) * fit).sum(axis=(1, 2)) / mass
        covariance = (left * right * fit).sum(axis=(1, 2)) / mass
        slope = np.clip((covariance + 4.) / (variance + 4.), .45, 2.25)
        bias = np.clip(ymean - slope * xmean, -80., 80.)
        residual = np.clip(bank * slope[:, None, None, :] + bias[:, None, None, :], 0., 255.) - raw

        score = support * heldout
        color_error += (np.maximum(np.abs(residual) - .5, 0.) * score[..., None]).sum(axis=(1, 2, 3))
        color_volume += 3. * score.sum()
        for axis in (1, 2):
            near, far = ((score[:-1, :], score[1:, :]) if axis == 1 else (score[:, :-1], score[:, 1:]))
            affinity = np.minimum(near, far)
            difference = np.maximum(np.abs(np.diff(residual, axis=axis)) - 1., 0.)
            edge_error += (difference * affinity[..., None]).sum(axis=(1, 2, 3))
            edge_volume += 3. * affinity.sum()
    return np.column_stack((color_error / color_volume, edge_error / max(edge_volume, 1.e-12)))
