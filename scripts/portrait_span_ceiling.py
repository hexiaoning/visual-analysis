"""Diagnostic upper bounds on gradient coverage by a fixed candidate bank."""
import numpy as np


def span_ceiling(references, candidates, relative=1.e-6):
    """Cosine attainable in a linear span of region-normalized gradient vectors.

    Rows should contain unit descriptors. Independent reference-specific
    coefficients and signed combinations are allowed only for this diagnostic.
    The result need not correspond to an image, much less a realistic one.
    """
    r, c = [np.asarray(x, dtype=np.float64) for x in (references, candidates)]
    if (r.ndim != 2 or c.ndim != 2 or not all(r.shape+c.shape)
            or r.shape[1] != c.shape[1] or not 0 <= relative < 1
            or not np.isfinite(r).all() or not np.isfinite(c).all()):
        raise ValueError("Expected two finite nonempty descriptor matrices")
    norms = np.linalg.norm(r, axis=1)
    if np.any(norms == 0.):
        raise ValueError("Reference direction undefined")
    r = r/norms[:, None]
    # Eigenvalues correspond to squared singular values. In double precision
    # the small Gram matrix avoids materializing a wide right-singular basis.
    values, vecs = np.linalg.eigh(c@c.T)
    keep = values > max(relative**2, np.finfo(float).eps*max(c.shape))*values[-1]
    if not np.any(keep):
        return np.zeros(len(r))
    coeff = (r@c.T)@vecs[:, keep]/np.sqrt(values[keep])
    return np.minimum(1., np.linalg.norm(coeff, axis=1))
