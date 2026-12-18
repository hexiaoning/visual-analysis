"""One-to-one coverage with a hard shape/texture bound and contour refinement."""
import ctypes as ct
from pathlib import Path

import numpy as np


class Contours:
    """Native multi-scale distance between registered alternatives."""

    def __init__(self, library):
        path = Path(library)
        if not path.is_absolute():
            raise ValueError('Absolute DLL path required')
        self._lib = ct.CDLL(str(path.resolve(strict=True)))
        fn = self._lib.portrait_contour_distances
        arr = np.ctypeslib.ndpointer
        fn.argtypes = [ct.c_uint32, arr(np.uint8, ndim=4, flags='C_CONTIGUOUS'), ct.c_uint64,
                       arr(np.float64, ndim=2, flags='C_CONTIGUOUS'), ct.c_uint64]
        fn.restype = ct.c_int
        self._run = fn

    def distances(self, pictures):
        if not 1 <= len(pictures) <= 24 or any(
                not isinstance(p, np.ndarray) or p.shape != (512, 512, 3)
                or p.dtype != np.uint8 for p in pictures):
            raise ValueError('Expected 1 to 24 aligned BGR8 alternatives')
        pixels = np.ascontiguousarray(pictures)
        n = len(pixels)
        out = np.empty((n, n), np.float64)
        if self._run(n, pixels, pixels.nbytes, out, out.size):
            raise RuntimeError('Contour comparison failed')
        if (not np.isfinite(out).all() or out.min() < 0 or out.diagonal().any()
                or not np.array_equal(out, out.T)):
            raise ArithmeticError('Invalid contour dissimilarity')
        return out


def constrained_costs(primary, contour, threshold):
    """Forbid out-of-bound assignments by placing them above all real costs."""
    base = np.asarray(primary, float)
    detail = np.asarray(contour, float)
    if (base.ndim != 2 or not 1 <= len(base) <= 24 or base.shape[1] != len(base)
            or detail.shape != base.shape or not 0 <= threshold <= 1.e12):
        raise ValueError('Invalid matrices or threshold')
    for mat in (base, detail):
        if (not np.isfinite(mat).all() or not np.array_equal(mat, mat.T)
                or mat.diagonal().any() or mat.min() < 0):
            raise ValueError('Expected symmetric nonnegative costs with zero diagonal')
    if detail.max() >= 1.e12:
        raise ValueError('No room for forbidden edges')
    return np.where(base <= threshold, detail, 1.e12)


def refine(graph, primary, contour, cover, *, slack=0.):
    """Optimize a common matching. Never combine two independent assignments."""
    if not 0. <= slack <= 1.:
        raise ValueError('Invalid relative allowance')
    baseline = cover.select(graph, primary)
    limit = baseline['bound']*(1.+slack)
    measured = constrained_costs(primary, contour, limit)
    result = cover.select(graph, measured)
    if (result['bound'] >= 1.e12 or len(result['ids']) != len(baseline['ids'])
            or result['groups'] != baseline['groups']):
        raise ArithmeticError('No valid refinement despite feasible baseline')
    return dict(ids=result['ids'], original=baseline, primary_limit=limit,
                contour_bound=result['bound'], contour_mean=result['mean'])


def predict(raw, upsample, decode, fit, infer, cover, contours):
    """Only raw is an observation. All operators are fixed and local."""
    from portrait_cell_fit import proposals, NAMES
    from portrait_injective_cover import pool
    from portrait_appearance_radius import pairwise
    from portrait_texture_alignment import descriptors

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('Expected one aligned 32px portrait')
    drafts, base, diagnostics = proposals(raw, upsample, decode, fit, infer)
    pictures, states, graph = pool(raw, drafts, base['points'], infer)
    primary = pairwise(states, np.stack([descriptors(p) for p in pictures]))
    contour = contours.distances(pictures)
    result = refine(graph, primary, contour, cover)
    labels = list(NAMES)+[f'{s}-{i+1}' for s in ('motion', 'mirror-motion') for i in range(8)]
    return [(labels[j], pictures[j]) for j in result['ids']], dict(**graph, **result, fit=diagnostics)
