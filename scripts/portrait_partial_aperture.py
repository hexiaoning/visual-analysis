"""Single-image eyelid occlusion with a protected visible aperture."""
import ctypes as ct
from itertools import combinations
from pathlib import Path

import numpy as np

from portrait_eyelid_support import UnsupportedGeometry, eye_gaps
from portrait_preimage import BlockMeanCamera

# Fraction of usable opening covered, fraction of that motion from the upper lid.
MODES = ((.38, .72), (.62, .38))
PARENTS = (3, 4)
CAMERA = BlockMeanCamera(16)


class Aperture:
    def __init__(self, path):
        path = Path(path)
        if not path.is_absolute():
            raise ValueError('Expected absolute path to aperture.dll')
        self.lib = ct.CDLL(str(path.resolve(strict=True)))
        fn = self.lib.portrait_partial_aperture
        ptr = np.ctypeslib.ndpointer
        color = ptr(np.uint8, ndim=3, flags='C_CONTIGUOUS')
        fn.argtypes = [color, ct.c_uint64, ptr(np.float64, ndim=2, flags='C_CONTIGUOUS'),
                       ct.c_uint64, ct.c_double, ct.c_double, color, ct.c_uint64,
                       ptr(np.uint8, ndim=2, flags='C_CONTIGUOUS'), ct.c_uint64]
        fn.restype = ct.c_int
        self._run = fn

    def draw(self, parent, points, amount, bias):
        if (not isinstance(parent, np.ndarray) or parent.shape != (512, 512, 3)
                or parent.dtype != np.uint8 or np.shape(points) != (98, 2)
                or not np.isfinite(points).all()):
            raise ValueError('Expected BGR8 parent and 98 finite landmarks')
        src = np.ascontiguousarray(parent)
        eyes = np.ascontiguousarray(points[60:76], np.float64)
        out = np.empty_like(src)
        mask = np.empty(src.shape[:2], np.uint8)
        status = self._run(src, src.nbytes, eyes, eyes.size, amount, bias, out,
                           out.nbytes, mask, mask.nbytes)
        if status == 1:
            raise ValueError('Invalid motion parameters')
        if status == 2:
            raise UnsupportedGeometry('Unreliable lid geometry or overlapping eye regions')
        if status:
            raise ArithmeticError(f'Native eyelid occlusion failed ({status})')
        return out, mask


def choose(graph, gaps, prior, candidates, parent_ids):
    """Append at most two new, mutually visible, partially open proposals."""
    gaps = np.asarray(gaps, float)
    edges = np.asarray(graph['edges'])
    good = np.asarray([v['eligible'] for v in graph['diagnostics']])
    n = len(good)
    if (not prior or len(set(prior)) != len(prior) or gaps.shape != (n, 2)
            or not np.isfinite(gaps).all() or edges.shape != (n, n)
            or edges.dtype != bool or good.dtype != bool or edges.diagonal().any()
            or not np.array_equal(edges, edges.T)
            or len(parent_ids) != len(candidates) or len(candidates) > 4
            or len(set(candidates)) != len(candidates) or set(prior).intersection(candidates)
            or any(not 0 <= i < n for ids in (prior, candidates, parent_ids) for i in ids)
            or not good[prior].all() or any(not edges[i, j] for i, j in combinations(prior, 2))):
        raise ValueError('Invalid eye proposal graph or previous selection')
    eligible = []
    for j, src in zip(candidates, parent_ids):
        change = gaps[src]-gaps[j]
        if (good[j] and edges[j, prior].all() and min(gaps[j]) >= 2.5
                and min(change) >= 1.25 and abs(change[0]-change[1]) <= 4.):
            eligible.append(j)

    def rank(extra):
        # Maximize the smallest bilateral separation, then the sum.
        added = list(extra)
        pairs = [(i, j) for i in prior for j in added]+list(combinations(added, 2))
        sep = [float(np.abs(gaps[i]-gaps[j]).min()) for i, j in pairs]
        return -len(extra), -min(sep, default=0.), -sum(sep), extra

    extra = min((s for size in range(3) for s in combinations(eligible, size)
                 if all(edges[i, j] for i, j in combinations(s, 2))), key=rank)
    return list(prior)+list(extra)


def expand(raw, pics, record, infer, aperture):
    """Only derived observations are used. Evaluate all additions against the same anchor."""
    from portrait_expression_sampler import graph
    from portrait_shape_statistics import locate

    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or len(pics) != 31 or np.shape(record['points']) != (31, 98, 2)
            or not all(CAMERA.contains(raw, pics[i]) for i in PARENTS)):
        raise ValueError('Expected 31 proposals and matching camera input')
    marks = list(np.float32(record['points']))
    output = list(pics)
    prior = record['groups']['blink']
    info = []
    parents = []
    for i in PARENTS:
        for amount, bias in MODES:
            parents.append(i)
            try:
                p, mask = aperture.draw(pics[i], marks[i], amount, bias)
                if not CAMERA.contains(raw, p):
                    raise ArithmeticError('Sensor replay failed')
                points = locate(p, infer)
                try:
                    eye_gaps(points)
                except ValueError as exc:
                    raise UnsupportedGeometry('Unreliable rendered geometry') from exc
            except UnsupportedGeometry:
                p, points = pics[i], marks[i]
                info.append(dict(skipped=True, protected=0, edited=0))
            else:
                info.append(dict(skipped=False, protected=int((mask == 1).sum()),
                                 edited=int((mask == 2).sum())))
            output.append(p)
            marks.append(points)
    # Reuse the existing pairwise graph. Quality and edge tests are local to
    # each pair and the common first picture, independent of the pool size.
    new = list(range(31, len(output)))
    ids = sorted(set([0]+list(prior)+list(PARENTS)))+new
    _, local = graph([output[i] for i in ids], [marks[i] for i in ids])
    for j, row in enumerate(info):
        if row['skipped'] or not row['protected']:
            local['diagnostics'][len(ids)-4+j]['eligible'] = False
    gaps = np.stack([eye_gaps(marks[i]) for i in ids])
    index = ids.index
    result = choose(local, gaps, list(map(index, prior)), list(map(index, new)), list(map(index, parents)))
    return output, dict(ids=[ids[j] for j in result], prior=prior, info=info, mapping=ids,
                        gaps=gaps.tolist(), points=np.asarray(marks).tolist(),
                        diagnostics=local['diagnostics'], edges=local['edges'])


def exchange(pictures, result):
    """Replace at most two representatives without reducing the output size.

    Preserve any previously accepted full blink. Minimize the worst distance
    from any quality-passing proposal to a representative, then its mean.
    """
    from portrait_appearance_radius import pairwise
    from portrait_expression_sampler import graph
    from portrait_texture_alignment import descriptors

    if len(pictures) != 35 or np.shape(result['points']) != (35, 98, 2):
        raise ValueError('Expected 35 scored drafts')
    states, record = graph(pictures, np.float32(result['points']))
    cost = pairwise(states, np.stack([descriptors(p) for p in pictures]))
    good = np.asarray([d['eligible'] for d in record['diagnostics']])
    for j, info in enumerate(result['info'], 31):
        if info['skipped'] or not info['protected']:
            good[j] = False
    # Blink hypotheses that failed the bilateral gate stay excluded.
    for j in range(27, 31):
        if j not in result['prior']:
            good[j] = False
    return replace(result['prior'], good, np.asarray(record['edges']), cost)


def replace(prior, allowed, edges, cost):
    """Exact bounded search over non-duplicate replacements."""
    if (not prior or len(set(prior)) != len(prior) or any(not 0 <= j < 31 for j in prior)
            or allowed.shape != (35,) or allowed.dtype != bool or not allowed[prior].all()
            or edges.shape != (35, 35) or edges.dtype != bool or edges.diagonal().any()
            or not np.array_equal(edges, edges.T)
            or any(not edges[i, j] for i, j in combinations(prior, 2))
            or cost.shape != edges.shape or not np.isfinite(cost).all()
            or cost.min() < 0 or cost.diagonal().any() or not np.array_equal(cost, cost.T)):
        raise ValueError('Invalid replacement problem')

    def rank(ids):
        nearest = cost[allowed][:, ids].min(1)
        return float(nearest.max()), float(nearest.mean())

    ids = list(prior)
    best = baseline = rank(ids)
    count = 0
    other = [j for j in range(35) if allowed[j] and j not in prior and not 27 <= j < 31]
    for n in (1, 2):
        for removed in combinations([j for j in prior if j < 27], n):
            keep = [j for j in prior if j not in removed]
            pool = [j for j in other if edges[j, keep].all()]
            for added in combinations(pool, n):
                if added[-1] < 31 or (n == 2 and not edges[added[0], added[1]]):
                    continue
                count += 1
                trial = keep+list(added)
                value = rank(trial)
                if value < best:
                    ids, best = trial, value
    return dict(ids=ids, original=baseline, achieved=best, tried=count)


def predict(raw, upsample, decode, fit, infer, cover, aperture, *, fixed_count=False):
    # Capture the existing 31 proposals via the common first-pass routine.
    from portrait_eyelid_support import first_pass
    pics, names, rec = first_pass(raw, upsample, decode, fit, infer, cover)
    out, report = expand(raw, pics, rec, infer, aperture)
    if fixed_count:
        report['replacement'] = exchange(out, report)
        report['ids'] = report['replacement']['ids']
    names = list(names)+[f'partial-{i}-{j}' for i in PARENTS for j in range(len(MODES))]
    return [(names[i], out[i]) for i in report['ids']], report
