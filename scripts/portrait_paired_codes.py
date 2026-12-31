"""Generate alternative GFPGAN codes from the conditional spread of paired data."""
import numpy as np


def offsets(codes, observed, spread=1.):
    """Estimate a local residual mean and symmetric endpoint directions.

    The sharp endpoints have no privileged time order. Use singular vectors
    of their weighted differences and cover both signs of the first two axes.
    """
    if (codes.ndim != 4 or codes.shape[1:] != (3, 16, 512) or len(codes) < 4
            or observed.shape != (16, 512) or not np.isfinite(codes).all()
            or not np.isfinite(observed).all() or not np.isfinite(spread) or spread < 0):
        raise ValueError("Invalid exposure codes or spread")
    x, left, right = codes.astype('f').transpose(1, 0, 2, 3)
    error = np.mean((x[:, :10]-observed[:10])**2, axis=(1, 2))
    width = max(1.e-6, float(np.median(error))*.15)
    w = np.exp(-(error-error.min())/width)
    w /= w.sum()
    base = ((left+right)*.5-x).reshape(len(x), -1)
    mean = w@base
    velocity = ((left-right)*.5).reshape(len(x), -1)
    residual = np.concatenate([base-mean, velocity])
    residual *= np.sqrt(np.tile(w, 2))[:, None]
    values, vectors = np.linalg.eigh(residual@residual.T)
    axes = vectors[:, -2:].T@residual
    # Four quadrature points share the variation of the two leading axes.
    steps = axes*np.sqrt(2.)*spread
    hypotheses = mean+np.stack([steps[1], -steps[1], steps[0], -steps[0]])
    return hypotheses.reshape(4, 16, 512).astype('f')
