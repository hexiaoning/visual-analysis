"""Offline selection preserving separate representatives for compatible groups."""
import ctypes as ct
from pathlib import Path

import numpy as np


def _mask(bits):
    return sum(1 << int(i) for i in np.flatnonzero(bits))


class Cover:
    """Win64 matcher for at most 31 already rendered hypotheses."""

    def __init__(self, library):
        path = Path(library)
        if not path.is_absolute():
            raise ValueError('Expected an absolute library path')
        self._lib = ct.CDLL(str(path.resolve(strict=True)))
        fn = self._lib.portrait_injective_cover
        array = np.ctypeslib.ndpointer
        fn.argtypes = [ct.c_uint32, array(np.uint32, ndim=1, flags='C_CONTIGUOUS'),
                       array(np.float64, ndim=2, flags='C_CONTIGUOUS'), ct.c_uint32,
                       array(np.float64, ndim=1, flags='C_CONTIGUOUS')]
        fn.restype = ct.c_uint32
        self._fn = fn

    def select(self, graph, distances):
        allowed = np.asarray([v['eligible'] for v in graph['diagnostics']])
        edges = np.asarray(graph['edges'])
        n = len(allowed)
        d = np.ascontiguousarray(distances, dtype=np.float64)
        if (not 1 <= n <= 31 or allowed.dtype != bool or allowed.shape != (n,)
                or edges.dtype != bool or edges.shape != (n, n) or d.shape != (n, n)):
            raise ValueError('Invalid availability, adjacency or costs')
        masks = np.array([_mask(row) for row in edges], np.uint32)
        stats = np.empty(3)
        answer = self._fn(n, masks, d, _mask(allowed), stats)
        if not answer:
            raise ValueError('Invalid coverage problem')
        ids = [i for i in range(n) if (answer >> i) & 1]
        if (not allowed[ids].all() or any(not edges[i, j] for i in ids for j in ids if i != j)
                or d[ids][:, allowed].min(0).max() > stats[0]):
            raise ArithmeticError('Inconsistent assignment')
        return dict(ids=ids, bound=float(stats[0]), mean=float(stats[1]), groups=int(stats[2]))


def pool(raw, drafts, points, infer):
    from portrait_expression_sampler import graph
    from portrait_lid_modes import alternatives
    from portrait_shape_statistics import locate
    from portrait_preimage import BlockMeanCamera

    if (raw.shape != (32, 32, 3) or len(drafts) != 7 or np.shape(points) != (7, 98, 2)
            or not all(BlockMeanCamera(16).contains(raw, p) for p in drafts)):
        raise ValueError('Expected seven registered drafts of one 32px observation')
    pictures = list(drafts)
    for parent in (3, 4):
        pictures.extend(alternatives(raw, pictures[parent], points[parent]))
    marks = list(np.float32(points))+[locate(p, infer) for p in pictures[7:]]
    states, info = graph(pictures, marks)
    return pictures, states, info


def predict(raw, upsample, decode, fit, infer, cover):
    from portrait_cell_fit import proposals, NAMES
    from portrait_appearance_radius import pairwise
    from portrait_texture_alignment import descriptors

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('Expected a single aligned 32px BGR8 portrait')
    drafts, base, report = proposals(raw, upsample, decode, fit, infer)
    pics, states, graph = pool(raw, drafts, base['points'], infer)
    costs = pairwise(states, np.stack([descriptors(p) for p in pics]))
    result = cover.select(graph, costs)
    names = list(NAMES)+[f'{side}-{j+1}' for side in ('motion', 'mirror-motion') for j in range(8)]
    return [(names[i], pics[i]) for i in result['ids']], dict(**graph, **result, fit=report)
