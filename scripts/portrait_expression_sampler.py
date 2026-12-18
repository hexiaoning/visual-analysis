"""Separate eye direction, nasal contour and mouth exposure in one registered face."""
from itertools import combinations
import cv2
import numpy as np

import portrait_gaze_evidence as gaze
import portrait_contour_selection as ranking
import portrait_regional_grid as grid
import portrait_local_eigenmodes as local
from portrait_phase_correction import project_face

contour = gaze.contour
S = gaze.S
WEIGHTS = np.array([1., 1., 1., 1., 1., 1., .72, .40, .65])
LABELS = contour.LABELS+tuple('expression-'+str(i+1) for i in range(8))


def _distance2(a, b):
    x = a*WEIGHTS
    y = b*WEIGHTS
    return np.maximum(0., (x*x).sum(1)[:, None]+(y*y).sum(1)-2*x@y.T)


def _plan(states, goals, eligible):
    """Simulate one complete face per target. Preserve both eyes from one source."""
    # No candidate may depend on a reference or a different photograph.
    ids = np.flatnonzero(eligible)
    if not len(ids):
        raise ValueError('No admissible sources')
    blocks = ([0, 1, 6, 7], [2], [3, 4, 5, 8])
    choices = np.empty((len(goals), 3), int)
    joined = np.empty_like(goals)
    for i, dims in enumerate(blocks):
        target = goals[:, None, dims]
        delta = target-states[ids][:, dims]
        choice = ((delta*WEIGHTS[dims])**2).sum(2).argmin(1)
        choices[:, i] = ids[choice]
        joined[:, dims] = states[ids[choice]][:, dims]
    # These are anticipated post-projection responses. Selection will use
    # newly measured landmarks and contrast, never these predictions.
    moves = np.clip((goals[:, 6:]-joined[:, 6:])*S[6:]*1.5, [-4., -1., -40.], [4., 1., 40.])
    moves[joined[:, 4]*S[4] < 3., 2] = 0.
    joined[:, 6:] += moves*[.69, .49, .53]/S[6:]
    uncovered = _distance2(states[ids], goals).min(0)
    trials = _distance2(joined, goals)
    available = np.ones(len(goals), bool)
    for _ in range(8):
        err = np.minimum(trials, uncovered)
        objective = .65*err.mean(1)+.35*np.sqrt(np.mean(err**2, 1))
        objective[~available] = np.inf
        if not available.any():
            break
        i = int(objective.argmin())
        uncovered = err[i]
        available &= _distance2(joined, joined[[i]])[:, 0] > .08
        yield choices[i].tolist(), moves[i].tolist()


def _window(points, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype('i')], 1)
    # Keep a fixed rim along the eyelids and lip boundary.
    return np.maximum(cv2.distanceTransform(mask, cv2.DIST_L2, 5)-1., 0.)


def _eyes(pic, points, shift):
    _, u, v, scale = contour.pose.stats.frame(points)
    # The distance transform is 1-Lipschitz. A displacement gradient
    # below one prevents the remapping from folding across the lids.
    direction = np.float32(scale*(shift[0]*u+shift[1]*v))
    weight = np.zeros(pic.shape[:2], np.float32)
    for a in (60, 68):
        dist = _window(points[a:a+8], weight.shape)
        weight = np.maximum(weight, np.minimum(1., dist/max(3., 1.95*np.linalg.norm(direction))))
    y, x = np.indices(weight.shape, dtype=np.float32)
    return cv2.remap(pic, x-weight*direction[0], y-weight*direction[1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _mouth(pic, points, change):
    if change == 0 or contour.pose.stats.measurements(points)[4] < 3.:
        return pic
    p = pic.astype('f')
    dist = _window(points[88:96], p.shape[:2])
    alpha = np.clip(dist/3., 0., 1.)[..., None]
    # Alter interior luminance only. A dim mouth remains dim in shadow
    # and existing highlights cannot be clipped by this bounded curve.
    return p+alpha*change*(p/127.5)*(2.-p/127.5)


def render(raw, pics, points, indices, move):
    if (len(indices) != 3 or any(type(i) is not int or not 0 <= i < len(pics) for i in indices)
            or np.shape(move) != (3,) or not np.isfinite(move).all()
            or (np.abs(move) > [4., 1., 40.]).any()):
        raise ValueError('Invalid sources or expression controls')
    a, b, c = indices
    top = _eyes(pics[a], points[a], move)
    bottom = _mouth(pics[c], points[c], move[2])
    # Preserve the two eyelids as a unit. Move transitions away from
    # the nostrils and the vermilion boundary, then enforce camera means.
    y = np.arange(512, dtype='f')[:, None, None]
    eye_end = np.clip(np.max(points[a][60:76, 1])+11., 248., 267.)
    mouth_start = np.clip(np.min(points[c][76:88, 1])-11., 311., 333.)
    upper = np.clip((eye_end+8.-y)/16., 0., 1.)
    lower = np.clip((y-mouth_start+8.)/16., 0., 1.)
    upper = upper*upper*(3.-2.*upper)
    lower = lower*lower*(3.-2.*lower)
    mixed = upper*top+(1.-upper-lower)*pics[b]+lower*bottom
    return project_face(raw, pics[0], np.clip(np.rint(mixed), 0, 255).astype('u1'))


def variants(raw, pics, points, goals, eligible):
    if (len(pics) != 13 or np.shape(points) != (13, 98, 2)
            or np.shape(eligible) != (13,) or np.asarray(eligible).dtype != bool
            or np.ndim(goals) != 2 or np.shape(goals)[1] != 9 or not len(goals)
            or not np.isfinite(goals).all() or not np.isfinite(points).all()
            or not all(contour.CAMERA.contains(raw, p) for p in pics)):
        raise ValueError('Expected 13 aligned portraits and finite hypotheses')
    states = np.stack([gaze.measure(p, q) for p, q in zip(pics, points)])
    for ids, move in _plan(states, goals, eligible):
        yield render(raw, pics, points, ids, move), dict(ids=ids, move=move)


def graph(pics, points, *, cell=16):
    return _measured_graph(pics, points, local._quality, cell=cell)


def _measured_graph(pics, points, quality_check, *, cell):
    states = np.stack([gaze.measure(p, q) for p, q in zip(pics, points)])
    from portrait_texture_alignment import descriptors
    sig = [(s[:6], descriptors(p)[4].reshape(4, -1)) for p, s in zip(pics, states)]
    quality = quality_check(pics, sig, cell=cell)
    edges = np.zeros((len(pics), len(pics)), bool)
    for i, j in combinations(range(len(pics)), 2):
        d = abs(states[i]-states[j])*S
        energy = np.sqrt(np.mean((sig[i][1]-sig[j][1])**2, 1))
        gaze_diff = d[6] >= 3. and min(energy[:2]) >= .018
        lips_diff = d[8] >= 35. and min(states[i, 4], states[j, 4])*S[4] >= 3. and energy[3] >= .018
        edges[i, j] = edges[j, i] = grid.distinct(sig[i], sig[j]) or gaze_diff or lips_diff
    return states, dict(diagnostics=quality, edges=edges.tolist())


def choose(states, goals, record, count, *, preserve=()):
    """Search all compatible sets of a fixed size using only whole-face costs."""
    n = len(states)
    if (not 1 <= n <= 21 or np.shape(states) != (n, 9) or not np.isfinite(states).all()
            or type(count) is not int or not 1 <= count <= 5 or np.ndim(goals) != 2
            or np.shape(goals)[1] != 9 or not len(goals) or not np.isfinite(goals).all()):
        raise ValueError('Bad hypothesis count or state')
    edges = np.asarray(record['edges'])
    keep = np.asarray([r['eligible'] for r in record['diagnostics']])
    if (edges.shape != (n, n) or edges.dtype != bool or not np.array_equal(edges.T, edges)
            or edges.diagonal().any() or keep.shape != (n,) or keep.dtype != bool
            or not keep.any() or len(set(preserve)) != len(preserve)
            or any(type(i) is not int or not 0 <= i < n or not keep[i] for i in preserve)):
        raise ValueError('Bad graph')
    pool = np.flatnonzero(keep).tolist()
    cost = np.sqrt(_distance2(states, goals))
    def rank(ids):
        e = cost[list(ids)].min(0)
        return .55*e.mean()+.30*np.mean(e**4)**.25+.15*e.max(), ids
    feasible = (ids for ids in combinations(pool, count) if set(preserve).issubset(ids)
                and all(edges[i, j] for i, j in combinations(ids, 2)))
    best = min(feasible, key=rank, default=None)
    if best is None:
        raise ValueError('Insufficient distinct candidates')
    result = []
    while len(result) < len(best):
        result.append(min((i for i in best if i not in result),
                          key=lambda i: rank(tuple(result+[i]))))
    return result


def search(raw, pics, points, bank, model, infer, *, original=None):
    states, base = graph(pics, points)
    mean = contour.center(raw, states[:5, :6], bank)
    support = contour.support(mean, bank['residual'])
    goals = gaze.scenarios(raw, states, mean, bank['residual'], model)
    allowed = [r['eligible'] for r in base['diagnostics']]
    offered = list(variants(raw, pics, points, goals, allowed))
    allpics = list(pics)+[p for p, _ in offered]
    coords = list(points)+[contour.pose.stats.locate(p, infer) for p, _ in offered]
    states, rec = graph(allpics, coords)
    old = contour.select(pics, infer) if original is None else original
    count = len(old['ids'])
    baseline = ranking.choose(states[:13, :6], old, support, count)
    return allpics, dict(**rec, baseline=baseline,
                         rerank=choose(states[:13], goals, base, count),
                         chosen=choose(states, goals, rec, count),
                         plans=[q for _, q in offered],
                         states=states.tolist(), points=np.array(coords).tolist(),
                         goal_center=goals.mean(0).tolist())


def predict(raw, guides, upsample, decode, bank, response, model, infer):
    parents = list(contour.pose.aperture.predict(raw, guides, upsample, decode))
    pics = parents+[q for q, _ in contour.variants(raw, parents, bank, response, infer)]
    points = [contour.pose.stats.locate(p, infer) for p in pics]
    allpics, rec = search(raw, pics, points, bank, model, infer)
    return [(LABELS[i], allpics[i]) for i in rec['chosen']]
