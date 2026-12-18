"""Cover the empirical errors of a frozen five-decode portrait generator."""
from itertools import combinations

import numpy as np

import portrait_aperture_regression as aperture
import portrait_appearance_separation as separation
import portrait_shape_atlas as atlas
import portrait_shape_statistics as stats
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

LABELS = aperture.LABELS + tuple(f'geometry-{i+1}' for i in range(8))


def _features(states):
    # Both the consensus and the disagreement with the unaltered decode
    # are available for a new observation. Target measurements are not.
    middle = states.mean(axis=1)
    return np.concatenate([middle, states[:, 0]-middle], axis=1)


def calibrate(parents, targets):
    """Inputs in physical landmark units. Residuals are leave-one-out."""
    x = np.asarray(parents, float)
    y = np.asarray(targets, float)
    if (x.ndim != 3 or x.shape[1:] != (5, 6) or len(x) < 24 or y.shape != (len(x), 6)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('Expected paired geometry for at least 24 observations')
    states = x / atlas.SCALES
    data = _features(states)
    mean = data.mean(0)
    scale = np.maximum(.20, data.std(0))
    design = np.column_stack([np.ones(len(x)), (data-mean)/scale])
    penalty = np.diag([0.] + [1.4*len(x)]*data.shape[1])
    inverse = np.linalg.solve(design.T@design + penalty, design.T)
    residual = y/atlas.SCALES - states.mean(axis=1)
    beta = inverse@residual
    leverage = np.einsum('ij,ji->i', design, inverse)
    errors = (residual-design@beta)/(1.-leverage[:, None])
    return dict(mean=mean, scale=scale, beta=beta, errors=errors)


def distribution(parents, model):
    points = np.asarray(parents, float)
    if points.shape != (5, 6) or not np.isfinite(points).all():
        raise ValueError('Expected five six-dimensional geometry measurements')
    states = points/atlas.SCALES
    feature = _features(states[None])[0]
    norm = np.clip((feature-model['mean']) / model['scale'], -3., 3.)
    center = states.mean(0) + np.clip(np.r_[1., norm]@model['beta'], -.65, .65)
    # Preserve correlations within each observed residual, including the tails.
    support = center + model['errors']
    if support.ndim != 2 or support.shape[1] != 6 or not np.isfinite(support).all():
        raise ValueError('Invalid residual bank')
    return center, support


def _distance(a, b):
    return np.sqrt(np.mean((a[:, None]-b[None])**2, axis=2))


def _loss(misses):
    # Pay attention to the worst represented tenth as well as the majority.
    k = max(1, misses.shape[-1]//10)
    return .65*misses.mean(-1) + .35*np.partition(misses, -k, axis=-1)[..., -k:].mean(-1)


def _request(support, actual, requested):
    missed = _distance(support, np.stack(actual)).min(1)
    predicted = np.minimum(_distance(support, support), missed[None])
    risk = _loss(predicted)
    if requested:
        # A direction can be difficult to realize. Do not request it repeatedly.
        risk[_distance(support, np.stack(requested)).min(1) < .03] = np.inf
    return support[int(risk.argmin())]


def variants(raw, parents, model, infer, *, count=8):
    """Close the loop on the actual post-projection geometry after each edit."""
    if (type(count) is not int or not 1 <= count <= 8 or len(parents) != 5
            or np.shape(raw) != (32, 32, 3) or any(
                not BlockMeanCamera(16).contains(raw, p) for p in parents)):
        raise ValueError('Expected five parents of a single 32px observation')
    pts = [stats.locate(pic, infer) for pic in parents]
    measured = np.stack([stats.measurements(p) for p in pts])
    center, support = distribution(measured, model)
    actual = list(measured/atlas.SCALES)
    anchor = parents[0]
    basis = atlas._basis(pts[0], measured[0])
    eye, mouth = measured[0, [0, 4]]
    limit = np.array([min(7., .58*max(eye, 0.)), 9., 13., 18.,
                      min(12., .60*max(mouth, 0.)), 10.])/atlas.SCALES
    prior = np.diag([.76, .60, .66, .62, .76, .58])
    requested, controls, observed = [], [], []
    for i in range(count):
        goal = center if not i else _request(support, actual, requested)
        requested.append(goal)
        best = None
        for attempt in range(2):
            # Fit a regularized response to previous probes on this face.
            response = prior
            if controls:
                x, y = np.stack(controls), np.stack(observed)
                response = np.linalg.solve(x.T@x + 2.*np.eye(6), x.T@y + 2.*prior)
            delta = goal-actual[0] if best is None else goal-best[2]
            step = np.linalg.solve(response@response.T + .075*np.eye(6), response@delta)
            move = step if best is None else best[3]+.8*step
            move = np.clip(move, -limit, limit)
            for _ in range(8):
                draft = atlas._warp(anchor, basis, move*atlas.SCALES)
                if draft is not None:
                    break
                move *= .76
            if draft is None:
                raise ArithmeticError('No regular deformation')
            pic = project_face(raw, anchor, draft)
            state = stats.measurements(stats.locate(pic, infer))/atlas.SCALES
            controls.append(move)
            observed.append(state-actual[0])
            error = float(np.linalg.norm(state-goal))
            if best is None or error < best[0]:
                best = error, pic, state, move
            if error < .45:
                break
        error, pic, state, move = best
        actual.append(state)
        yield pic, dict(goal=goal.tolist(), actual=state.tolist(), motion=move.tolist(),
                        error=error, attempts=attempt+1)


def select(pics, model, infer):
    """Estimate coverage of unseen geometry while enforcing visibility and quality."""
    if len(pics) != len(LABELS):
        raise ValueError('Expected five initial and eight geometry candidates')
    graph = separation.choose(pics, infer)
    states = np.stack([stats.measurements(stats.locate(p, infer)) for p in pics])
    _, support = distribution(states[:5], model)
    error = _distance(support, states/atlas.SCALES)
    core = graph['core']
    pool = [i for i, q in enumerate(graph['diagnostics']) if q['eligible']]
    dist = np.array(graph['distances'])
    allowed = np.array(graph['edges'])

    def cost(ids):
        residual = _loss(error[:, ids].min(axis=1))
        spread = dist[:, ids].min(1)
        return float(residual+.20*spread[:5].mean()+.10*spread[pool].mean()), len(ids), ids

    sets = [ids for n in range(1, min(5, len(pool))+1) for ids in combinations(pool, n)
            if all(allowed[i, j] for i, j in combinations(ids, 2))]
    equal = min((s for s in sets if len(s) == len(core)), key=cost)
    graph.update(old=core, equal=list(equal), flexible=graph['ids'], ids=list(min(sets, key=cost)))
    return graph


def predict(raw, bank, upsample, decode, model, infer):
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents+[pic for pic, _ in variants(raw, parents, model, infer)]
    chosen = select(pics, model, infer)['ids']
    return [(LABELS[i], pics[i]) for i in chosen]
