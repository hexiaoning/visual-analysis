"""Whole-set selection and offline inference for one aligned observation.

Calibration rows contain only six historical residuals per portrait. A distance
is not a probability. All quality and visibility decisions refer to rendered
images, including after any optional local correction.
"""
import ctypes
from pathlib import Path

import numpy as np


def _rows(x):
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all() or (abs(a) > 1e6).any():
        raise ValueError('Expected finite calibrated six-dimensional coordinates')
    return a


def _mask(values):
    return sum(1 << int(j) for j in np.flatnonzero(values))


class Selector:
    """Call the Windows implementation through the research adapter."""

    def __init__(self, library, offsets):
        self.offsets = _rows(offsets).copy()
        if not 1 <= len(self.offsets) <= 4096:
            raise ValueError('Missing or oversized calibration sample')
        self.offsets.flags.writeable = False
        lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        fn = lib.select_faces
        u32 = ctypes.c_uint32
        u64 = ctypes.c_uint64
        block = np.ctypeslib.ndpointer(np.float64, ndim=2, flags='C_CONTIGUOUS')
        vector = lambda t: np.ctypeslib.ndpointer(t, ndim=1, flags='C_CONTIGUOUS')
        fn.argtypes = [u32, block, vector(np.uint64), u64, u32, block, u64,
                       vector(np.uint32), vector(np.float64)]
        fn.restype = ctypes.c_int
        self._select = fn

    def select(self, shapes, graph, *, limit=5000000):
        s = _rows(shapes)
        edges = np.asarray(graph['edges'])
        eligible = np.array([v['eligible'] for v in graph['diagnostics']])
        n = len(s)
        if (not 5 <= n <= 64 or edges.shape != (n, n) or edges.dtype != bool
                or eligible.shape != (n,) or eligible.dtype != bool
                or type(limit) is not int or not n < limit <= 2**53):
            raise ValueError('Invalid visibility graph or search limit')
        masks = np.array([_mask(row) for row in edges], np.uint64)
        ids = np.empty(n, dtype=np.uint32)
        stats = np.empty(4)
        count = self._select(n, s, masks, _mask(eligible), len(self.offsets), self.offsets,
                             limit, ids, stats)
        if not 0 < count <= n:
            raise ValueError('Native selector rejected graph or calibration')
        chosen = ids[:count].tolist()
        if (not eligible[chosen].all() or len(set(chosen)) != count
                or any(not edges[j, k] for i, j in enumerate(chosen) for k in chosen[:i])):
            raise RuntimeError('Invalid representatives returned by selector')
        return dict(ids=chosen, mean=float(stats[0]), worst=float(stats[1]),
                    nodes=int(stats[2]), exact=bool(stats[3]))


def predict(raw, guides, upsample, decode, bank, response, model, residual,
            infer, prior, velocity, selector, *, refine=False):
    """Select across all rendered hypotheses. Returns labeled images and diagnostics."""
    import portrait_phase_selection as phase
    import portrait_velocity as sampling
    from portrait_expression_sampler import graph
    from portrait_shape_statistics import locate

    sampling._check(raw)
    base, info, labels = phase.previous.generate(
        raw, guides, upsample, decode, bank, response, model, residual, infer)
    pool, report = phase.extend(raw, base, info, prior, infer)
    labels += [f'phase-{j+1}' for j in range(len(pool)-len(base))]
    draws = list(sampling.generate(raw, base[0], velocity, decode))
    if refine:
        from portrait_mark_alternatives import alternatives
        draws = [q for q, _ in alternatives(raw, draws)]
    prefix = 'refined' if refine else 'velocity'
    labels += [f'{prefix}-{j+1}' for j in range(len(draws))]
    pics = pool+draws
    points = list(np.float32(report['points']))+[locate(p, infer) for p in draws]
    states, record = graph(pics, points)
    result = selector.select(states[:, :6], record)
    return [(labels[j], pics[j]) for j in result['ids']], result
