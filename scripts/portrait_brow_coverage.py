"""Learn and cover correlated errors of one specific offline face decoder."""
import numpy as np

import portrait_brow_profiles as brows
import portrait_shape_atlas as atlas
import portrait_shape_statistics as geometry
from portrait_preimage import BlockMeanCamera


def fit(predicted, clear):
    """Return an aggregate calibration without retaining training photographs."""
    x, y = np.asarray(predicted, dtype=float), np.asarray(clear, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 6 or len(x) < 16 or x.shape != y.shape
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Need paired six-dimensional measurements')
    center = np.median(x, axis=0)
    scale = np.maximum(.75, np.std(x, axis=0))
    features = np.clip((x-center)/scale, -2.5, 2.5)
    target = np.clip(y-x, -1.75, 1.75)
    bias = target.mean(axis=0)
    features -= features.mean(axis=0)
    beta = np.linalg.solve(features.T@features+len(x)*np.eye(6), features.T@(target-bias))
    residuals = target-bias-features@beta
    # Estimate irreducible shape variation, then shrink the correlations.
    cov = np.cov(residuals.T)
    cov = .78*cov+.22*np.diag(np.diag(cov))
    values, vectors = np.linalg.eigh(cov)
    axes = vectors[:, -2:].T
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    modes = np.sqrt(np.maximum(values[-2:], 0.))[:, None]*axes
    offset = np.clip((x-center)/scale, -2.5, 2.5).mean(axis=0)
    return {k: v.tolist() for k, v in dict(center=center, scale=scale, beta=beta,
                                           bias=bias-offset@beta, modes=modes).items()}


def plans(state, model):
    """Use normalized shape for regression, physical landmark units for rendering."""
    center, scale, beta, bias, modes = [np.asarray(model[k], float) for k in
                                         ('center', 'scale', 'beta', 'bias', 'modes')]
    if (center.shape != (6,) or scale.shape != (6,) or beta.shape != (6, 6)
            or bias.shape != (6,) or modes.shape != (2, 6) or np.min(scale) <= 0
            or np.shape(state) != (6,) or not all(np.isfinite(z).all()
                                                  for z in [center, scale, beta, bias, modes, state])):
        raise ValueError('Invalid calibration')
    correction = bias+np.clip((state/atlas.SCALES-center)/scale, -2.5, 2.5)@beta
    limit = np.array([min(5., max(state[0], 0.)*.45), 8., 9., 13.,
                      min(10., max(state[4], 0.)*.45), 8.])
    gain = atlas.SCALES*np.array([1.75, 2., 1.8, 1.45, 1.55, 1.55])
    for a, b in [(0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]:
        requested = correction+.98*(a*modes[0]+b*modes[1])
        yield np.clip(gain*requested, -limit, limit)


def render(anchor, points, model):
    state = geometry.measurements(points)
    basis = brows._protect(points, atlas._basis(points, state))
    for j, change in enumerate(plans(state, model)):
        for factor in (1., .8, .6, .4, .2):
            draft = atlas._warp(anchor, basis, change*factor)
            if draft is not None:
                yield j+1, draft, change*factor
                break
        else:
            raise ValueError('Could not bound deformation')


def pool(raw, anchor, infer, model):
    camera = BlockMeanCamera(16)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8 or not camera.contains(raw, anchor)):
        raise ValueError('Need a matched 32px observation and 512px anchor')
    points = geometry.locate(anchor, infer)
    yield 0, anchor, 0., np.zeros(6)
    for j, draft, request in render(anchor, points, model):
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        pic = camera.project_smooth(raw, draft)
        if not camera.contains(raw, pic):
            raise ArithmeticError('Failed replay')
        yield j, pic, cost, request


def representatives(states, costs, strengths):
    """Cover the measured set at minimum worst-case normalized shape distance."""
    from itertools import combinations
    values = np.asarray(states, dtype=float)
    n = len(values)
    if (not 1 <= n <= 6 or values.shape != (n, 6) or len(costs) != n or len(strengths) != n
            or not all(np.isfinite(z).all() for z in (values, costs, strengths))
            or min(costs) < 0 or min(strengths) < 0):
        raise ValueError('Invalid candidates')
    eligible = [0]+[j for j in range(1, n) if costs[j] <= 3.
                    and .85*strengths[0] <= strengths[j] <= 1.20*strengths[0]]
    delta = np.abs(values[:, None]-values)
    dist = np.sqrt(np.mean(delta**2, axis=-1))
    # Require a large individual difference or movement in at least two traits.
    visible = (delta.max(axis=-1) >= .95) | ((delta >= .53).sum(axis=-1) >= 2)
    best = None
    for count in range(1, min(len(eligible), 4)+1):
        for ids in combinations(eligible, count):
            if not all(visible[i, j] for i, j in combinations(ids, 2)):
                continue
            gap = dist[np.ix_(eligible, ids)].min(axis=1)
            loss = float(gap.max()+.5*gap.mean()+.022*count)
            key = loss, 0 not in ids, sum(costs[i] for i in ids), ids
            if best is None or key < best:
                best = key
    return best[-1]


def select(rows, infer):
    from portrait_texture_alignment import descriptors

    states = [geometry.measurements(geometry.locate(p, infer))/atlas.SCALES for _, p, _, _ in rows]
    strengths = [float(descriptors(p)[4].std()) for _, p, _, _ in rows]
    return representatives(states, [z[2] for z in rows], strengths), np.stack(states), strengths


def predict(raw, detail, decode, infer, model):
    """Keep the original panel and add only visually separated shape hypotheses."""
    from portrait_detail_branches import restore

    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError('Expected a 32px area observation')
    anchor = BlockMeanCamera(16).project_smooth(raw, decode(restore(raw, detail)))
    rows = list(pool(raw, anchor, infer, model))
    chosen, _, _ = select(rows, infer)
    return anchor, [(i, rows[i][1]) for i in chosen if i != 0]
