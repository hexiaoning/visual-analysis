"""Match complete portraits to central and tail hypotheses without rewarding outliers."""
import numpy as np

import portrait_compatible_cover as cover

sampler = cover.sampler
REGIONS = ([0, 1, 6, 7], [2], [3, 4, 5, 8])
WEIGHT = np.array([1., 1., 1., 1., 1., 1., .23, .13, .17])


def uncertainty(states, recent, history, center):
    """Mix empirical errors and synthetic stress directions, preserving correlations."""
    x = cover.states9(states)
    center = np.asarray(center, float)
    if len(x) < 5 or center.shape != (9,) or not np.isfinite(center).all():
        raise ValueError('Expected five guide decodes and a finite center')
    base = x[:5].mean(0)
    cal = cover.support(x, recent, history)-base
    n = len(history)+len(recent)
    middle = base+.75*np.clip(center-base, -.75, .75)
    draws = cal[:n]-np.median(cal[:n], axis=0)
    # Retain the broad range, but assign substantial weight to the center.
    return np.vstack((middle+.55*draws, middle+draws, base+cal[n:]))


def distances(states, targets):
    x = cover.states9(states)*WEIGHT
    y = cover.states9(targets)*WEIGHT
    d = (x*x).sum(1)[:, None]+(y*y).sum(1)-2*x@y.T
    return np.sqrt(np.maximum(0., d)/6.)


def penalties(cost, eligible):
    """Regret for each possible world relative to the best eligible complete face."""
    floor = cost[eligible].min(0)
    lost = np.maximum(0., cost-floor)
    relative = lost/(.18+floor)
    return .68*relative+.22*lost+.10*cost


def score(errors):
    e = np.asarray(errors)
    return .77*e.mean(-1)+.16*np.mean(e**3, axis=-1)**(1/3)+.07*e.max(-1)


def choose(states, targets, graph):
    _, allowed = cover._graph(graph)
    cost = distances(states, targets)
    if len(cost) != len(allowed):
        raise ValueError('Mismatched graph and measurements')
    matrix = penalties(cost, allowed)

    def rank(ids):
        return float(score(matrix[list(ids)].min(0))), -len(ids), ids

    winner = min(cover.maximal(graph), key=rank)
    out = []
    while len(out) < len(winner):
        out.append(min((i for i in winner if i not in out),
                       key=lambda j: rank(tuple(out+[j]))))
    return dict(ids=out, loss=rank(winner)[0])


def combinations(states, targets, graph, limit=8):
    """Propose new whole faces from the already verified views of one observation."""
    _, allowed = cover._graph(graph)
    ids = np.flatnonzero(allowed)
    x = cover.states9(states)
    y = cover.states9(targets)
    if len(allowed) != len(x) or len(x) > 29 or type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError('Expected up to 29 parents and at most eight new attempts')
    joint = np.empty_like(y)
    triples = np.empty((len(y), 3), int)
    for j, columns in enumerate(REGIONS):
        delta = y[:, None, columns]-x[ids][:, columns]
        index = ids[((delta*WEIGHT[columns])**2).sum(2).argmin(1)]
        triples[:, j] = index
        joint[:, columns] = x[index][:, columns]
    keep = np.unique(triples, axis=0, return_index=True)[1]
    keep = keep[np.ptp(triples[keep], axis=1) > 0]
    if not len(keep):
        return
    joint = joint[keep]
    # Compare expected gain to the unfiltered pool. Avoid spending the
    # budget on rediscovering an existing but mutually conflicting face.
    floor = distances(x[ids], y).min(0)
    trial = distances(joint, y)
    available = distances(joint, x[ids]).min(1) > .045
    for _ in range(limit):
        if not available.any():
            break
        gain = np.maximum(0., floor-trial)/(.18+floor)
        benefit = .6*gain.mean(1)+.4*np.sqrt((gain**2).mean(1))
        i = np.where(available, benefit, -1.).argmax()
        if benefit[i] <= 0:
            break
        yield triples[keep[i]].tolist()
        floor = np.minimum(floor, trial[i])
        available &= distances(joint, joint[[i]])[:, 0] > .13
        available[i] = False


def splice(raw, upper, middle, lower):
    """Only two transition strips may change. Keep the eyes, nose and lips intact."""
    if (np.shape(raw) != (32, 32, 3)
            or not all(cover.CAMERA.contains(raw, p) for p in (upper, middle, lower))):
        raise ValueError('All three parents must reproduce the same observation')
    out = middle.copy()
    out[:240] = upper[:240]
    out[336:] = lower[336:]
    # Each strip covers two complete sensor rows. Constrain the correction
    # to the central face and preserve a margin at both ends of the ramp.
    y, x = np.indices((32, 224))
    t = np.clip((y-4.)/23., 0., 1.)
    w = (t*t*(3.-2.*t))[..., None]
    locked = (y < 4) | (y >= 28) | (x < 3) | (x >= 221)
    for top, a, b in ((240, upper, middle), (304, middle, lower)):
        box = np.s_[top:top+32, 144:368]
        draft = np.rint((1.-w)*a[box]+w*b[box]).astype('u1')
        out[box] = cover.CAMERA.project_smooth(raw[top//16:top//16+2, 9:23],
                                               draft, preserve=locked, feather=4.)
    return out


def extend(raw, pics, graph, center, recent, history, infer):
    if not 5 <= len(pics) <= 29 or np.shape(graph['points']) != (len(pics), 98, 2):
        raise ValueError('Incorrect parent pool')
    if not all(cover.CAMERA.contains(raw, p) for p in pics):
        raise ValueError('Parent fails replay')
    states = graph['states']
    targets = uncertainty(states, recent, history, center)
    original = choose(states, targets, graph)
    recipes = list(combinations(states, targets, graph))
    extra = [splice(raw, pics[a], pics[b], pics[c]) for a, b, c in recipes]
    points = list(np.float32(graph['points']))+[cover.pose.stats.locate(q, infer) for q in extra]
    pool = list(pics)+extra
    measured, final = sampler.graph(pool, points)
    # Discard regional estimates. Recheck real edges, quality and all nine
    # measurements on the finished whole face before allowing selection.
    chosen = choose(measured, targets, final)
    return pool, dict(**final, points=np.array(points).tolist(), states=measured.tolist(),
                      recipes=recipes, original=original, chosen=chosen)


def generate(raw, guides, upsample, decode, bank, response, model, residual, infer):
    """Return the complete candidate pool before choosing an output subset."""
    contour = sampler.contour
    parents = list(contour.pose.aperture.predict(raw, guides, upsample, decode))
    pics = parents+[q for q, _ in contour.variants(raw, parents, bank, response, infer)]
    pts = [cover.pose.stats.locate(p, infer) for p in pics]
    pool, rec = sampler.search(raw, pics, pts, bank, model, infer)
    final, graph = cover.complete(raw, pool, rec, residual, bank['residual'], response, infer)
    images, report = extend(raw, final, graph, rec['goal_center'], residual, bank['residual'], infer)
    names = list(sampler.LABELS)+[f'gap-{i+1}' for i in range(len(final)-21)]
    names += [f'joint-{i+1}' for i in range(len(report['recipes']))]
    return images, report, names


def predict(raw, guides, upsample, decode, bank, response, model, residual, infer, *,
            selection='balanced'):
    if selection not in ('balanced', 'minimax', 'appearance'):
        raise ValueError('Unknown selection rule')
    images, report, names = generate(raw, guides, upsample, decode, bank, response, model,
                                     residual, infer)
    selected = select_final(images, report, selection)
    return [(names[i], images[i]) for i in selected['ids']]


def select_final(images, report, selection):
    if selection == 'balanced':
        return report['chosen']
    if selection == 'minimax':
        return minimax(report['states'], report)
    if selection == 'appearance':
        from portrait_appearance_radius import evaluate
        return evaluate(images, report)
    raise ValueError('Unknown selection rule')


def radius(states, graph, selected):
    """Largest possible excess distance over the eligible pool in the feature metric.

    For any target t take its nearest eligible parent p. Triangle inequality bounds
    d(t, selected) - d(t, pool) by d(p, selected); equality holds for the worst p
    when t=p. This does not bound errors of the generator or human judgements.
    """
    edges, allowed = cover._graph(graph)
    x = cover.states9(states)
    ids = list(selected)
    if (len(x) != len(allowed) or not ids or any(type(j) is not int or not 0 <= j < len(x)
            or not allowed[j] for j in ids) or len(set(ids)) != len(ids)
            or not all(edges[j, k] for j in ids for k in ids if j != k)):
        raise ValueError('Expected an eligible mutually distinct selection')
    # Use direct subtraction so exactly coincident states have distance zero.
    delta = (x[:, None]-x[ids])*WEIGHT
    gap = np.sqrt((delta**2).sum(2)/6.).min(1)
    worst = int(np.where(allowed, gap, -1.).argmax())
    return dict(radius=float(gap[worst]), witness=worst)


def minimax(states, graph):
    """Minimize the worst feature loss among visible sets, without a reference image."""
    _, allowed = cover._graph(graph)
    x = cover.states9(states)
    if len(x) != len(allowed):
        raise ValueError('Mismatched graph and states')
    delta = (x[:, None]-x[allowed])*WEIGHT
    cost = np.sqrt((delta**2).sum(2)/6.)

    def rank(ids):
        gap = cost[list(ids)].min(0)
        return float(gap.max()), float(gap.mean()), -len(ids), ids

    ids = list(min(cover.maximal(graph), key=rank))
    return dict(ids=ids, **radius(states, graph, ids))
