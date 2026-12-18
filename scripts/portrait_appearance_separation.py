"""Extrapolate reversible local motions between same-observation hypotheses."""
from itertools import combinations

import cv2
import numpy as np

import portrait_aperture_regression as aperture
import portrait_local_eigenmodes as local
import portrait_regional_grid as grid
from portrait_phase_correction import ROI, project_face
from portrait_preimage import BlockMeanCamera

LABELS = aperture.LABELS + tuple('flow-'+s for s in aperture.LABELS[1:])


def _motion(first, second):
    # Move texture in the direction from second to first. The inverse
    # resampling coordinates for this extension point toward second.
    y, x = np.indices(first.shape, dtype=np.float32)

    def flow(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 23, 4, 7, 1.5, 0)

    f = flow(first, second)
    reverse = cv2.remap(flow(second, first), x+f[..., 0], y+f[..., 1],
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    weight = np.exp(-np.sum((reverse+f)**2, axis=-1)/2.)
    # Suppress folded contours and weakly constrained movement in flat areas.
    def smooth(p):
        return cv2.GaussianBlur(p, (0, 0), 4.)
    vec = smooth((f-reverse)*weight[..., None]*.5)
    vec /= (smooth(weight)+.15)[..., None]
    norm = np.linalg.norm(vec, axis=2)
    amplitude = min(2.3, 3.3/max(.1, float(np.percentile(norm, 94))))
    taper = np.clip(np.minimum.reduce([y, x, len(y)-1-y, x.shape[1]-1-x])/25., 0, 1)
    return vec*(amplitude*taper/np.sqrt(1.+(amplitude*norm/4.8)**2))[..., None]


def extrapolate(first, second):
    """Extend a pair before applying the observation-specific replay test."""
    for p in (first, second):
        if not isinstance(p, np.ndarray) or p.dtype != np.uint8 or p.shape != (512, 512, 3):
            raise ValueError('Expected a pair of 512px BGR8 images')
    a, b = [cv2.cvtColor(p[ROI], cv2.COLOR_BGR2GRAY) for p in (first, second)]
    draft = first.copy()
    if not np.array_equal(a, b):
        y, x = np.indices(a.shape, dtype=np.float32)
        f = _motion(a, b)
        draft[ROI] = cv2.remap(first[ROI], x+f[..., 0], y+f[..., 1],
                               cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return draft


def variants(raw, parents):
    local._luma(raw)
    if len(parents) != 5 or any(not BlockMeanCamera(16).contains(raw, p) for p in parents):
        raise ValueError('Expected five aligned proposals for a single observation')
    for i, j in ((1, 2), (2, 1), (3, 4), (4, 3)):
        draft = extrapolate(parents[i], parents[j])
        if np.array_equal(draft, parents[i]):
            yield draft
        else:
            yield project_face(raw, parents[0], draft)


def representatives(eligible, distances, edges, budget=5, *, exact=False):
    """Find mutually distinct representatives, including for overlapping groups."""
    ok = np.asarray(eligible)
    dist = np.asarray(distances, float)
    adj = np.asarray(edges)
    if (ok.ndim != 1 or not 1 <= ok.size <= 13 or ok.dtype != bool or not ok.any()
            or type(budget) is not int or not 1 <= budget <= 5
            or dist.shape != (ok.size, ok.size) or adj.shape != dist.shape
            or not np.isfinite(dist).all() or (dist < 0).any()
            or not np.allclose(dist, dist.T) or np.any(dist.diagonal())
            or adj.dtype != bool or not np.array_equal(adj, adj.T) or adj.diagonal().any()):
        raise ValueError('Invalid appearance graph')
    pool = np.flatnonzero(ok).tolist()
    # Coverage is measured on the original eligible decodes. Extrapolation
    # must not change their weight by adding many variants of one feature.
    core = [i for i in pool if i < 5] or pool

    def risk(ids):
        missed = dist[:, ids].min(axis=1)
        return (.50*missed[core].mean()+.30*missed[pool].mean()+.20*missed[pool].max(),
                len(ids), ids)

    subsets = (ids for n in range(1, min(budget, len(pool))+1)
               for ids in combinations(pool, n) if (not exact or n == budget) and all(adj[i, j] for i, j in combinations(ids, 2)))
    best = min(subsets, key=risk, default=None)
    if best is None:
        raise ValueError('Not enough distinct eligible proposals')
    return sorted(best, key=lambda i: risk((i,)))


def select(pics, infer):
    if len(pics) != len(LABELS):
        raise ValueError('Expected five originals and four motion extensions')
    return choose(pics, infer)


def choose(pics, infer):
    """Use the same visibility and quality gates for additional generators."""
    if not 5 <= len(pics) <= 13:
        raise ValueError('Expected five originals and up to eight extensions')
    sig = [grid.profile(p, infer) for p in pics]
    check = local._quality(pics, sig)
    good = [r['eligible'] for r in check]
    adj = np.zeros((len(pics), len(pics)), bool)
    distance = np.zeros_like(adj, float)
    for i, j in combinations(range(len(pics)), 2):
        a, b = sig[i], sig[j]
        adj[i, j] = adj[j, i] = grid.distinct(a, b)
        delta = np.sqrt(np.mean((a[0]-b[0])**2))
        band = np.sqrt(np.mean((a[1]-b[1])**2))
        distance[i, j] = distance[j, i] = np.hypot(delta, .35*band/.025)
    def solve(n):
        return representatives(good[:n], distance[:n, :n], adj[:n, :n])
    return dict(ids=solve(len(pics)), core=solve(5), diagnostics=check,
                edges=adj.tolist(), distances=distance.tolist())


def predict(raw, bank, upsample, decode, infer):
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents+list(variants(raw, parents))
    return [(LABELS[i], pics[i]) for i in select(pics, infer)['ids']]
