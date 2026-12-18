"""Whole-set coverage for a single blurred face under pairwise visibility constraints."""

import numpy as np

from portrait_preimage import BlockMeanCamera
import portrait_expression_sampler as sampler

CAMERA = BlockMeanCamera(16)
from portrait_brow_eye_budget import constrain

pose = sampler.contour.pose
WEIGHTS = np.array([1., 1., 1., 1., 1., 1., .38, .24, .33])


def _graph(record):
    edges = np.asarray(record['edges'])
    good = np.asarray([v['eligible'] for v in record['diagnostics']])
    n = len(good)
    if (not 1 <= n <= 37 or good.shape != (n,) or good.dtype != bool or not good.any()
            or edges.shape != (n, n) or edges.dtype != bool or edges.diagonal().any()
            or not np.array_equal(edges.T, edges)):
        raise ValueError('Inconsistent quality or visibility graph')
    return edges, good


def maximal(record):
    """Enumerate all inclusion-maximal compatible sets using pivoted Bron-Kerbosch."""
    edges, good = _graph(record)
    vertices = np.flatnonzero(good).tolist()
    neighbors = {i: {j for j in vertices if edges[i, j]} for i in vertices}

    def visit(selected, candidates, excluded):
        if not candidates:
            if not excluded:
                yield tuple(sorted(selected))
            return
        pivot = max(candidates | excluded, key=lambda k: (len(neighbors[k] & candidates), -k))
        for j in sorted(candidates - neighbors[pivot]):
            yield from visit(selected+(j,), candidates & neighbors[j], excluded & neighbors[j])
            candidates.remove(j)
            excluded.add(j)

    yield from visit((), set(vertices), set())


def states9(values):
    x = np.asarray(values, float)
    if x.ndim != 2 or x.shape[1] != 9 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected complete nine-component measurements')
    return x


def calibrate(predicted, references):
    """Recenter whole-face errors measured on separate calibration portraits."""
    preds = np.asarray(predicted, float)
    real = states9(references)
    if preds.shape != (len(real), 21, 9) or len(real) < 16 or not np.isfinite(preds).all():
        raise ValueError('Separate paired portraits required')
    means = preds[:, :5].mean(1)
    residual = real-means
    limit = np.maximum(.30, np.quantile(abs(residual), .94, axis=0))
    return np.clip(residual, -limit, limit)


def support(states, residual, historical):
    # The historical errors encode typical geometry. Recent errors preserve
    # associations with gaze, aperture and brightness within one subject.
    recent = states9(residual)
    if (np.shape(historical) != (84, 6) or not np.isfinite(historical).all()
            or len(recent) < 16):
        raise ValueError('Missing calibration records')
    center = states9(states)[:5].mean(0)
    rng = np.random.default_rng(715)
    extended = recent[rng.permutation(len(recent))]
    old = np.column_stack([historical, np.resize(extended[:, 6:], (len(historical), 3))])
    z = np.vstack([recent, old])
    z = np.clip(z, -np.quantile(abs(z), .975, axis=0), np.quantile(abs(z), .975, axis=0))
    # Use reflected tails so a one-sided calibration miss cannot suppress
    # the corresponding change on the opposite side of the center.
    tail = np.diag(np.maximum(.4, np.std(z, axis=0)*2.9))
    return center+np.vstack([z, 1.42*z, -1.42*z, tail, -tail, np.zeros(9)])


def distance(a, b):
    x, y = states9(a)*WEIGHTS, states9(b)*WEIGHTS
    sq = (x*x).sum(1)[:, None]+(y*y).sum(1)-2.*x@y.T
    return np.sqrt(np.maximum(0., sq)/np.sum(WEIGHTS**2))


def risk(errors):
    # Strictly increasing in each uncovered distance, so enumerating
    # maximal sets loses no possible improvement over arbitrary subsets.
    return .46*errors.mean(-1)+.34*np.mean(errors**4, -1)**.25+.20*errors.max(-1)


def select(states, goals, graph):
    cost = distance(states, goals)
    if len(cost) != len(graph['diagnostics']):
        raise ValueError('State and visibility counts differ')
    candidates = list(maximal(graph))

    def score(ids):
        return float(risk(cost[list(ids)].min(0))), -len(ids), ids

    best = min(candidates, key=score)
    ordered = []
    while len(ordered) < len(best):
        ordered.append(min((j for j in best if j not in ordered),
                           key=lambda i: score(tuple(ordered+[i]))))
    return dict(ids=ordered, sets=len(candidates), max_size=max(map(len, candidates)),
                risk=score(best)[0])


def _requests(states, goals, response, eligible):
    # Linearize only for proposing motions. Ranking always uses actual
    # post-projection measurements. Keep correlated mouth changes intact.
    cap = np.stack([pose._limits(s[:6]) for s in states])
    inv = np.linalg.solve(response.T@response+.055*np.eye(6), response.T)
    start = np.flatnonzero(eligible)
    missing = distance(states[start], goals).min(0)
    chosen = np.argsort(-missing, kind='stable')[:48]
    delta = goals[chosen, :6]-states[start, None, :6]
    moves = np.clip(delta@inv, -cap[start, None], cap[start, None])
    for j, i in enumerate(start):
        moves[j] = [constrain(v, states[i, :6]*pose.S) for v in moves[j]]
    projected = np.repeat(states[start], len(chosen), axis=0)
    controls = moves.reshape(-1, 6)
    projected[:, :6] += controls@response
    parents = np.repeat(start, len(chosen))
    return parents, controls, projected, missing


def proposals(raw, pics, points, states, goals, graph, response, count=8):
    states = states9(states)
    goals = states9(goals)
    _, eligible = _graph(graph)
    if (len(pics) != len(states) or len(pics) != len(eligible) or not 1 <= count <= 8
            or np.shape(points) != (len(pics), 98, 2) or not np.isfinite(points).all()
            or np.shape(response) != (6, 6) or not np.isfinite(response).all()
            or not all(sampler.contour.CAMERA.contains(raw, p) for p in pics)):
        raise ValueError('Expected registered images, landmarks and finite motion response')
    parents, controls, projected, missing = _requests(states, goals, response, eligible)
    error = distance(projected, goals)
    available = np.ones(len(projected), bool)
    bases = {}
    for _ in range(count):
        if not available.any():
            break
        loss = risk(np.minimum(error, missing))+.0006*np.mean(controls**2, 1)
        loss[~available] = np.inf
        i = int(loss.argmin())
        j = int(parents[i])
        if j not in bases:
            bases[j] = pose.atlas._basis(points[j], states[j, :6]*pose.S)
        step = controls[i].copy()
        for _ in range(12):
            draft = pose.atlas._warp(pics[j], bases[j], step*pose.S)
            if draft is not None:
                break
            step *= .8
        if draft is None:
            raise ArithmeticError('Unstable contour motion')
        forecast = states[j].copy()
        forecast[:6] += step@response
        missing = np.minimum(missing, distance(forecast[None], goals)[0])
        available &= distance(projected, forecast[None])[:, 0] > .25
        available[i] = False
        yield pose.project_face(raw, pics[0], draft), dict(parent=j, motion=step.tolist())



def smooth(raw, anchor, pic):
    if (anchor.shape != (512, 512, 3) or pic.shape != anchor.shape
            or not all(CAMERA.contains(raw, p) for p in (pic, anchor))):
        raise ValueError('Expected registered inputs')
    out = anchor.copy()
    roi = np.s_[144:400, 144:368]
    y, x = np.indices((256, 224), dtype='f')
    edge = np.minimum.reduce([x, y, 223-x, 255-y])
    ramp = np.clip((edge-3.)/23., 0., 1.)
    w = (ramp*ramp*(3.-2.*ramp))[..., None]
    draft = np.rint(anchor[roi]+w*(pic[roi].astype('f')-anchor[roi])).astype('u1')
    out[roi] = CAMERA.project_smooth(raw[9:25, 9:23], draft, preserve=edge < 3., feather=8.)
    return out


def complete(raw, pics, record, residual, historical, response, infer):
    if len(pics) != 21:
        raise ValueError('Expected the five decodes, eight contour and eight expression samples')
    states = np.asarray(record['states'])
    goals = support(states, residual, historical)
    old = select(states, goals, record)
    trials = list(proposals(raw, pics, np.float32(record['points']), states, goals,
                            record, response))
    allpics = list(pics)+[q for q, _ in trials]
    images = [smooth(raw, pics[0], p) for p in allpics]
    points = [pose.stats.locate(p, infer) for p in images]
    new, graph = sampler.graph(images, points)
    # Recompute both comparators on the finished pixels. Candidates cannot
    # be restored to the unsmoothed state merely to get more output slots.
    prefix = dict(diagnostics=graph['diagnostics'][:21],
                  edges=np.array(graph['edges'])[:21, :21])
    first = select(new[:21], goals, prefix)
    choice = select(new, goals, graph)
    return images, dict(old=old, first=first, choice=choice, **graph,
                        states=new.tolist(), points=np.array(points).tolist(),
                        motions=[item for _, item in trials])


def predict(raw, guides, upsample, decode, bank, response, model, residual, infer):
    contour = sampler.contour
    parents = list(contour.pose.aperture.predict(raw, guides, upsample, decode))
    pics = parents+[q for q, _ in contour.variants(raw, parents, bank, response, infer)]
    pts = [pose.stats.locate(p, infer) for p in pics]
    pool, rec = sampler.search(raw, pics, pts, bank, model, infer)
    rendered, report = complete(raw, pool, rec, residual, bank['residual'], response, infer)
    return [(sampler.LABELS[i] if i < 21 else f'gap-{i-20}', rendered[i])
            for i in report['choice']['ids']]
