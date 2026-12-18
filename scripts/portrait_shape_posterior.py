"""Estimate a joint range of facial shapes and realize it using independent decodes."""
from itertools import combinations

import cv2
import numpy as np

import portrait_aperture_regression as aperture
import portrait_appearance_separation as separation
import portrait_shape_atlas as atlas
import portrait_shape_statistics as stats
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

S = atlas.SCALES
LABELS = aperture.LABELS + tuple(f'joint-{i+1}' for i in range(8))


def _features(parents, observed):
    middle = parents.mean(1)
    return np.stack([middle, parents[:, 0]-middle, parents.std(1), observed-middle,
                     parents[:, 1]-parents[:, 2], parents[:, 3]-parents[:, 4]], axis=1)


def _design(feat, center, spread):
    z = np.clip((feat-center)/spread, -3., 3.)
    # Each predicted correction sees its own measurements with more weight.
    return np.stack([np.column_stack([np.ones(len(z)), z[:, :, i], .18*z.reshape(len(z), -1)])
                     for i in range(6)])


def fit(parents, observed, targets, moves, responses):
    p, obs, t, m, r = [np.asarray(q, float) for q in (parents, observed, targets, moves, responses)]
    if (p.ndim != 3 or p.shape[1:] != (5, 6) or len(p) < 32 or
            t.shape != (len(p), 6) or obs.shape != t.shape or m.ndim != 2 or
            m.shape[1] != 6 or m.shape != r.shape or len(m) < 24 or
            not all(np.isfinite(q).all() for q in (p, obs, t, m, r))):
        raise ValueError('Expected complete finite paired observations and motion probes')
    p, obs, t = p/S, obs/S, t/S
    feat = _features(p, obs)
    center = np.median(feat, axis=0)
    spread = np.maximum(.15, feat.std(0))
    x = _design(feat, center, spread)
    delta = t-p.mean(1)
    # Regularize the slope coefficients, retaining the global intercept.
    penalty = np.diag([0.] + [.50*len(p)]*(x.shape[2]-1))
    inv = np.linalg.solve(x.transpose(0, 2, 1)@x+penalty, x.transpose(0, 2, 1))
    beta = np.einsum('ifn,ni->if', inv, delta)
    leverage = np.einsum('inf,ifn->ni', x, inv)
    residual = (delta-np.einsum('inf,if->ni', x, beta))/np.maximum(.05, 1.-leverage)
    # Shrink each correction toward the decoder consensus. Estimate the
    # weight from held-out residuals, never from the observation at inference.
    proposed = delta-residual
    weight = np.clip(np.sum(delta*proposed, axis=0) /
                     (.25+np.sum(proposed**2, axis=0)), 0., 1.)
    residual = delta-weight*proposed
    beta *= weight[:, None]
    # The actual response is attenuated by the optical projection.
    eye = np.eye(6)
    response = np.linalg.solve(m.T@m+4.*eye, m.T@r+2.*eye)
    return dict(center=center, spread=spread, beta=beta, weight=weight, residual=residual, response=response)


def posterior(states, proxy, model):
    feat = _features(states[None], proxy[None])
    x = _design(feat, model['center'], model['spread'])
    shift = np.einsum('inf,if->ni', x, model['beta'])[0]
    middle = states.mean(0) + np.clip(shift, -.85, .85)
    errors = model['residual']
    if (errors.ndim != 2 or errors.shape[1] != 6 or len(errors) < 32 or
            not np.isfinite(middle).all() or not np.isfinite(errors).all()):
        raise ValueError('Invalid conditional shape model')
    # Winsorize isolated failures of the landmark estimator. Keep observed
    # correlations and both sides of each one-dimensional uncertainty axis.
    limit = np.quantile(abs(errors), .975, axis=0)
    errors = np.clip(errors, -limit, limit)
    tail = np.diag(np.maximum(.65, 1.35*limit))
    return middle, middle+np.vstack([errors, -tail, tail])


def _proxy(raw, infer):
    up = cv2.resize(raw, (512, 512), interpolation=cv2.INTER_CUBIC)
    return stats.measurements(stats.locate(up, infer))/S


def _distance(left, right):
    return np.sqrt(np.mean((left[:, None]-right[None])**2, axis=2))


def _risk(misses):
    k = max(1, misses.shape[-1]//8)
    return .65*misses.mean(-1)+.35*np.partition(misses, -k, axis=-1)[..., -k:].mean(-1)

def _limits(state):
    eye, mouth = (state*S)[[0, 4]]
    # Bound the center stretch in the velocity model to [0.80, 1.25].
    lid = 2.*np.log(1.25)*max(5., .56*eye)
    return np.array([min(lid, max(0., eye)*.5), 8., 12., 16.,
                     min(11., max(0., mouth)*.55), 9.])/S


def _request(center, support, states, response, history):
    # Each target can be reached from any of five decodes. Simulate the
    # post-projection response first, including parent-dependent strain caps.
    targets = np.vstack([center, support])
    delta = targets[None]-states[:, None]
    inv = np.linalg.solve(response.T@response+.045*np.eye(6), response.T)
    cap = np.stack([_limits(s) for s in states])[:, None]
    moves = np.clip(delta@inv, -cap, cap)
    expected = (states[:, None]+moves@response).reshape(-1, 6)
    moves = moves.reshape(-1, 6)
    parents = np.repeat(np.arange(5), len(targets))
    effort = np.mean(moves*moves, axis=1)
    if not history:
        # Preserve an estimate near the conditional center.
        loss = np.mean((expected-center)**2, axis=1)+.008*effort
    else:
        actual = np.vstack([states, [h['actual'] for h in history]])
        current = _distance(support, actual).min(1)
        covered = np.minimum(current, _distance(expected, support))
        loss = _risk(covered)+.0015*effort
        # A failed direction still consumes a trial. Avoid repeating it.
        tried = np.array([h['predicted'] for h in history])
        loss += .04*np.maximum(0., .45-_distance(expected, tried).min(1))
    idx = int(loss.argmin())
    return int(parents[idx]), moves[idx], expected[idx]


def variants(raw, parents, model, infer):
    if (len(parents) != 5 or np.shape(raw) != (32, 32, 3) or
            not all(BlockMeanCamera(16).contains(raw, pic) for pic in parents)):
        raise ValueError('Expected five registered decodes from one observation')
    points = [stats.locate(p, infer) for p in parents]
    states = np.stack([stats.measurements(q) for q in points])/S
    center, support = posterior(states, _proxy(raw, infer), model)
    frames = [atlas._basis(q, s*S) for q, s in zip(points, states)]
    history = []
    for _ in range(8):
        # Update the response with this face's measured post-replay motion.
        response = model['response']
        if history:
            m = np.array([h['motion'] for h in history])
            shifts = np.array([h['actual']-states[h['parent']] for h in history])
            response = np.linalg.solve(m.T@m+4.*np.eye(6), m.T@shifts+4.*response)
        idx, move, forecast = _request(center, support, states, response, history)
        for _ in range(10):
            draft = atlas._warp(parents[idx], frames[idx], move*S)
            if draft is not None:
                break
            move *= .76
        if draft is None:
            raise ArithmeticError('Invalid motion')
        pic = project_face(raw, parents[0], draft)
        observed = stats.measurements(stats.locate(pic, infer))/S
        entry = dict(parent=idx, motion=move.tolist(), predicted=forecast.tolist(),
                     actual=observed.tolist(), center=center.tolist())
        history.append(entry)
        yield pic, entry


def select(raw, pics, model, infer):
    if len(pics) != 13 or not all(BlockMeanCamera(16).contains(raw, p) for p in pics):
        raise ValueError('Expected five decodes and eight motions of one image')
    graph = separation.choose(pics, infer)
    states = np.stack([stats.measurements(stats.locate(p, infer)) for p in pics])/S
    center, support = posterior(states[:5], _proxy(raw, infer), model)
    dist = _distance(support, states)
    typical = np.sqrt(np.mean((states-center)**2, axis=1))
    texture = np.array(graph['distances'])
    valid = [i for i, check in enumerate(graph['diagnostics']) if check['eligible']]
    old = graph['core']
    allowed = graph['edges']

    def score(ids):
        missed = dist[:, ids].min(1)
        spread = texture[:, ids].min(1)
        return (float(_risk(missed)+.12*min(typical[list(ids)])+
                      .12*spread[:5].mean()+.035*spread[valid].mean()), len(ids), ids)

    sets = [ids for n in range(1, min(5, len(valid))+1) for ids in combinations(valid, n)
            if all(allowed[i][j] for i, j in combinations(ids, 2))]
    same = min((s for s in sets if len(s) == len(old)), key=score)
    protected = min((s for s in sets if set(old).issubset(s)), key=score)
    graph.update(equal=list(same), flexible=list(min(sets, key=score)), old=old,
                 ids=list(protected), center=center.tolist())
    return graph


def predict(raw, bank, upsample, decode, model, infer):
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents+[p for p, _ in variants(raw, parents, model, infer)]
    return [(LABELS[i], pics[i]) for i in select(raw, pics, model, infer)['ids']]
