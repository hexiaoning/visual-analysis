"""Reference-only check of the information available to linear stage fusion."""
import numpy as np


def ceiling(gram, count):
    """Orthogonal projection length for each target onto a prediction span.

    The input Gram matrix contains normalized predictions followed by target
    vectors. Targets need not have unit length (e.g., an average over jitter).
    """
    g = np.asarray(gram, dtype=float)
    if (g.ndim != 2 or g.shape[0] != g.shape[1] or not 0 < count < len(g)
            or not np.isfinite(g).all() or not np.allclose(g, g.T)):
        raise ValueError("Expected symmetric joint inner products")
    eig, basis = np.linalg.eigh(g[:count, :count])
    good = eig > 1.e-12
    dots = basis[:, good].T@g[:count, count:]
    return np.sqrt(np.maximum(0., ((dots**2)/eig[good, None]).sum(0)))


def compare_spans(features, targets, subsets):
    """Compute optimistic bounds. A separate coefficient is allowed per feature."""
    a = np.asarray(features, dtype=float)
    b = np.asarray(targets, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Expected row matrices in a common feature space")
    a = a/np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1.e-12)
    z = np.vstack([a, b])
    gram = z@z.T
    out = []
    for ids in subsets:
        if not ids or min(ids) < 0 or max(ids) >= len(a):
            raise ValueError("Invalid prediction index")
        ix = [*ids, *range(len(a), len(z))]
        out.append(ceiling(gram[np.ix_(ix, ix)], len(ids)))
    return np.stack(out)