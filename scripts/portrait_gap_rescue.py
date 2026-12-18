"""Re-render large holes left by the pairwise portrait visibility gate.

Never change a selected image. A blocked face can be used as an input to
a new, independently checked rendering, never as a reason to waive a gate.
"""
import numpy as np

from portrait_elastic_profile import basis, render
from portrait_expression_sampler import graph
from portrait_joint_envelopes import CAMERA, SCALES, locate
from portrait_path_cover import geometry
from portrait_texture_alignment import descriptors

_VIS = np.array([.80, .80, .80, .76, .76, .76])
_RESPONSE = np.array([.53, .49, .53, .61, .52, .56])
_LIMIT = np.array([7., 10., 14., 20., 11., 12.])


def _validate(geom, report, chosen):
    n = len(geom)
    edge = np.asarray(report['edges'])
    valid = np.array([r['eligible'] for r in report['diagnostics']])
    if (not 1 <= n <= 176 or geom.shape != (n, 6) or not np.isfinite(geom).all()
            or valid.shape != (n,) or valid.dtype != bool or edge.shape != (n, n)
            or edge.dtype != bool or not np.array_equal(edge, edge.T) or edge.diagonal().any()
            or not chosen or len(set(chosen)) != len(chosen)
            or any(type(i) is not int or not 0 <= i < n or not valid[i] for i in chosen)
            or any(not edge[i, j] for i in chosen for j in chosen if i != j)):
        raise ValueError('Invalid pool or initial selection')
    return edge, valid


def sources(geom, report, chosen, count):
    """Farthest-first coverage of the missed joint configurations."""
    x = np.asarray(geom, float)
    edges, ok = _validate(x, report, chosen)
    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError('Invalid source count')
    missed = ok & ~edges[:, chosen].all(1)
    missed[chosen] = False
    gap = np.linalg.norm(x[:, None]-x[chosen], axis=2).min(1)
    result = []
    for _ in range(count):
        j = int(np.argmax(np.where(missed, gap, -1.)))
        if not missed[j] or gap[j] < .15:
            break
        result.append(j)
        missed[j] = False
        gap = np.minimum(gap, np.linalg.norm(x-x[j], axis=1))
    return result


def motions(center, blockers, energies, direction):
    """Seek a small exit from all blocking boxes and a second outward exit.

    Predicted texture is only a planning heuristic. The graph is evaluated
    again on the actual pixels and re-detected landmarks after projection.
    """
    x = np.asarray(center, float)
    b = np.asarray(blockers, float)
    t = np.asarray(energies, float)
    d = np.asarray(direction, float)
    if (b.ndim != 2 or not len(b) or b.shape[1] != 6 or t.shape != (len(b), 4)
            or x.shape != (6,) or d.shape != (6,) or np.any(t < 0)
            or any(not np.isfinite(v).all() for v in (x, b, t, d))):
        raise ValueError('Invalid gap')
    # Compute signed exits along every individual landmark coordinate.
    # Include two-coordinate corners for conflicts on opposite sides.
    moves = []
    for k in range(6):
        for sign in (-1., 1.):
            span = np.max((b[:, k]-x[k])*sign)+_VIS[k]+.22
            step = np.zeros(6)
            step[k] = sign*np.clip(span, .36, 1.48)
            moves.append(step)
    axes = np.array(moves)
    diag = [a+c for i, a in enumerate(axes) for c in axes[i+1:] if a@c == 0.]
    unit = d/max(np.linalg.norm(d), .01)
    trials = np.vstack((axes, diag, 1.18*unit, .64*axes+.85*unit))
    trials[:, [0, 4]] = np.maximum(trials[:, [0, 4]], -x[[0, 4]])
    raw = np.clip(trials*SCALES/_RESPONSE, -_LIMIT, _LIMIT)
    applied = raw*_RESPONSE/SCALES
    magnitude = np.linalg.norm(applied, axis=1)
    # Regional differences must include both eyes when the eye gate is used.
    texture = np.column_stack((np.minimum(t[:, 0], t[:, 1]), t[:, 2:]))/.012
    move = abs(applied)
    energy = np.column_stack((move[:, :2].max(1), move[:, 2], move[:, 3:].max(1)))
    visibility = np.hypot(texture[None], 1.5*energy[:, None])
    dist = abs(x+applied[:, None]-b)/_VIS
    motion = np.stack((dist[:, :, :2].max(2), dist[:, :, 2], dist[:, :, 3:].max(2)), axis=2)
    margin = np.minimum(visibility, motion).max(2)
    miss = np.maximum(0., 1.17-margin)
    cost = 5.*miss.max(1)+2.*miss.mean(1)+.055*np.sum((raw/_LIMIT)**2, axis=1)
    cost[magnitude < .18] = np.inf
    first = int(np.argmin(cost+.46*magnitude-.13*(applied@unit)))
    spread = np.linalg.norm(applied-applied[first], axis=1)
    second = int(np.argmin(cost+.36*(magnitude-1.08)**2-.54*(applied@unit)
                           +1.6*np.maximum(0., .85-spread)))
    return raw[[first, second]]


def augment(geom, report, previous, start, limit=6):
    """Reduce the largest old geometry gaps, including unblocked old images."""
    x = np.asarray(geom, float)
    ids = list(previous)
    edge, ok = _validate(x, report, ids)
    if (type(start) is not int or not max(ids) < start <= len(x)
            or type(limit) is not int or not 0 <= limit <= 16):
        raise ValueError('Bad expansion bounds')
    probes = x[ok]
    # Include radial excursions beyond existing proposals, to reward
    # outward changes that are not useful under pure interpolation.
    center = np.median(probes, axis=0)
    tail = probes+.55*(probes-center)
    tail[:, [0, 4]] = np.maximum(tail[:, [0, 4]], 0.)
    targets = np.vstack((probes, tail))
    sq = np.mean((targets[:, None]-x)**2, axis=2)
    error = sq[:, ids].min(1)
    history = []
    n = len(probes)

    def record():
        history.append(dict(worst=float(np.sqrt(error[:n].max())),
                            average=float(np.sqrt(error[:n]).mean()),
                            tail=float(np.sqrt(error[n:].max()))))
    record()
    for _ in range(limit):
        viable = np.flatnonzero(ok & edge[:, ids].all(1))
        if not len(viable):
            break
        reduced = np.minimum(error[:, None], sq[:, viable])
        gain = error[:, None]**2-reduced**2
        benefit = gain[:n].mean(0)+.16*gain[n:].mean(0)
        best = int(np.argmax(benefit))
        if benefit[best] < 1.e-12:
            break
        ids.append(int(viable[best]))
        error = reduced[:, best]
        record()
    return ids, history


def extend(raw, pictures, points, previous, infer, operator, *, count=8, limit=6):
    pics, marks, ids = list(pictures), list(points), list(previous)
    n = len(pics)
    if (not 1 <= n <= 128 or len(marks) != n
            or any(not CAMERA.contains(raw, pic) for pic in pics)):
        raise ValueError('Expected a pool with one common observation')
    g = geometry(marks)
    _, base = graph(pics, marks)
    parents = sources(g, base, ids, count)
    bands = {}

    def band(i):
        if i not in bands:
            bands[i] = descriptors(pics[i])[4].reshape(4, -1)
        return bands[i]

    steps = []
    for i in parents:
        conflicts = [j for j in ids if not base['edges'][i][j]]
        energy = np.array([np.sqrt(np.mean((band(i)-band(j))**2, axis=1)) for j in conflicts])
        nearest = ids[int(np.argmin(np.linalg.norm(g[ids]-g[i], axis=1)))]
        offsets = motions(g[i], g[conflicts], energy, g[i]-g[nearest])
        fields = basis(marks[i])
        for branch, off in enumerate(offsets):
            if branch and np.array_equal(off, offsets[0]):
                continue
            pic, grid = render(raw, pics[i], fields, off, operator)
            if not CAMERA.contains(raw, pic):
                raise ArithmeticError('Gap proposal changed observation')
            try:
                landmarks = locate(pic, infer)
                graph([pic], [landmarks])
            except ValueError:
                continue
            steps.append(dict(parent=i, conflicts=conflicts, nearest=nearest, branch=branch,
                              delta=off.tolist(), grid=grid.tolist()))
            pics.append(pic)
            marks.append(landmarks)
    _, report = graph(pics, marks)
    selected, trace = augment(geometry(marks), report, ids, n, limit)
    return pics, marks, dict(**report, start=n, prior=ids, ids=selected, steps=steps, trace=trace)
