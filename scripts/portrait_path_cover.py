"""Cover continuous chords in measured shape space with whole portrait images."""
from pathlib import Path
import ctypes
import cv2
import numpy as np

import portrait_joint_envelopes as joint
from portrait_expression_sampler import graph


def mask(flags):
    return sum(1 << i for i in np.flatnonzero(flags).tolist())


def geometry(points):
    return np.stack([joint.measurements(np.asarray(p, float))/joint.SCALES for p in points])


class PathCover:
    def __init__(self, path):
        if not Path(path).is_absolute():
            raise ValueError('Use an absolute library path')
        self.dll = ctypes.CDLL(str(Path(path).resolve(strict=True)))
        self.call = self.dll.path_cover
        array = np.ctypeslib.ndpointer
        real = array(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        bits = array(np.uint32, flags=('C_CONTIGUOUS', 'ALIGNED'))
        word = ctypes.c_uint32
        self.call.argtypes = [ctypes.c_int, real, bits, word, word, ctypes.c_int, word, real]
        self.call.restype = word

    def solve(self, states, record, count, *, fixed=(), targets=None):
        x = np.require(states, dtype=np.float64, requirements=['A', 'C'])
        edges = np.asarray(record['edges'])
        eligible = np.asarray([v['eligible'] for v in record['diagnostics']])
        domain = eligible if targets is None else np.asarray(targets)
        n = len(eligible)
        if (not 1 <= n <= 31 or x.shape != (n, 6) or edges.shape != (n, n)
                or edges.dtype != bool or eligible.dtype != bool or eligible.shape != (n,)
                or domain.dtype != bool or domain.shape != (n,) or type(count) is not int
                or not 1 <= count <= n or any(type(i) is not int or not 0 <= i < n for i in fixed)
                or len(set(fixed)) != len(fixed)):
            raise ValueError('Invalid path coverage problem')
        arcs = np.array([mask(row) for row in edges], np.uint32)
        stats = np.empty(6)
        result = self.call(n, x, arcs, mask(eligible), mask(domain), count,
                           sum(1 << i for i in fixed), stats)
        if not result:
            raise ValueError('Invalid states, graph or required sites')
        ids = [i for i in range(n) if result & (1 << i)]
        radius, rms, a, b, t, checked = stats.tolist()
        a, b = int(a), int(b)
        goal = (1.-t)*x[a]+t*x[b]
        actual = np.sqrt(np.mean((x[ids]-goal)**2, 1)).min()
        if (not np.isclose(actual, radius, atol=1.e-9, rtol=1.e-9) or not domain[[a, b]].all()
                or not eligible[ids].all() or len(ids) > count or not set(fixed) <= set(ids)
                or not all(edges[i, j] for i in ids for j in ids if i != j)):
            raise ArithmeticError('Invalid coverage witness')
        return dict(ids=ids, radius=radius, rms=rms, a=a, b=b, t=t, checked=int(checked))


def fill(raw, pictures, points, jacobian, budget, infer, flow, solver, *, trials=5):
    """Try to realize the worst covered state without interpolating pixel colors.

    Keep the path domain fixed during all probes. Only measured, reprojected
    images are selectable. Each retry resamples an original parent once.
    """
    if (type(trials) is not int or not 0 <= trials <= 8 or not 1 <= len(pictures) <= 31
            or len(points) != len(pictures) or raw.shape != (32, 32, 3)
            or not all(joint.CAMERA.contains(raw, pic) for pic in pictures)):
        raise ValueError('Expected a pool for one aligned 32px observation')
    pics, pts = list(pictures), list(points)
    n = len(pics)
    _, record = graph(pics, pts)
    states = geometry(pts)
    targets = [row['eligible'] for row in record['diagnostics']]
    start = best = solver.solve(states, record, budget)
    steps = []
    previous = []
    for _ in range(min(trials, 31-n)):
        a, b, t = best['a'], best['b'], best['t']
        goal = (1.-t)*states[a]+t*states[b]
        # Use the other endpoint, or a nearby independent parent, if the
        # first motion didn't close the gap. Don't repeat an identical probe.
        options = sorted((float(np.linalg.norm(states[i]-goal)), i)
                         for i in range(n) if targets[i] and
                         not any(j == i and np.linalg.norm(q-goal) < .03 for j, q in previous))
        if not options:
            break
        _, j = next((item for item in options if item[1] in (a, b)), options[0])
        previous.append((j, goal))
        u = joint.bounded(jacobian, goal-states[j])
        if np.linalg.norm(u) < .025:
            continue
        for retry in range(6):
            grid, area = flow.grid(pts[j], u)
            if area >= .55:
                break
            u *= .75
        if area < .55:
            continue
        draft = pics[j].copy()
        draft[joint.ROI] = cv2.remap(pics[j], grid, None, cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        q = joint.project_face(raw, pics[j], draft)
        if not joint.CAMERA.contains(raw, q):
            raise ArithmeticError('Changed input observation')
        p = joint.locate(q, infer)
        try:
            new = geometry([p])
            _, extended = graph(pics+[q], pts+[p])
        except ValueError:
            continue
        states = np.vstack((states, new))
        pics.append(q)
        pts.append(p)
        record = extended
        targets.append(False)
        after = solver.solve(states, record, budget, targets=targets)
        if after['radius'] > best['radius']+1.e-8:
            raise ArithmeticError('Lost a feasible selection')
        steps.append(dict(parent=j, goal=goal.tolist(), u=u.tolist(), area=area,
                          measured=new[0].tolist(), error=float(np.linalg.norm(goal-new[0])),
                          quality=record['diagnostics'][-1], selection=after))
        best = after
    return pics, pts, dict(initial=start, final=best, steps=steps, size=n, domain=targets,
                           edges=record['edges'], diagnostics=record['diagnostics'])


def retain(states, record, previous, budget, solver):
    """Protect an already distinct selection, then fill any residual gaps.

    For a conflicting legacy set, report the conflict and protect a largest
    compatible subset. Never describe that fallback as lossless.
    """
    from portrait_compatible_cover import maximal

    previous = list(previous)
    if (not previous or len(set(previous)) != len(previous) or len(previous) > budget
            or any(type(i) is not int or not 0 <= i < record['size'] for i in previous)):
        raise ValueError('Invalid legacy candidate set')
    valid = set(previous)
    edges = np.asarray(record['edges'])
    domain = record['domain']
    permitted = [i in valid and row['eligible'] for i, row in enumerate(record['diagnostics'])]
    if not any(permitted):
        raise ValueError('No eligible prior image')
    restricted = dict(edges=edges, diagnostics=[dict(eligible=q) for q in permitted])
    sets = list(maximal(restricted))
    k = max(map(len, sets))
    choices = [solver.solve(states, record, budget, fixed=ids, targets=domain)
               for ids in sets if len(ids) == k]
    winner = min(choices, key=lambda r: (r['radius'], r['rms'], r['ids']))
    return dict(**winner, lost=sorted(valid-set(winner['ids'])))


def predict(raw, upsample, decode, fit, infer, cover, aperture, flow, residuals,
            optics, heads, sections, solver, *, protect=True):
    import portrait_optical_layers as optical
    import portrait_section_views as views
    old, record = optical.predict(raw, upsample, decode, fit, infer, cover, aperture,
                                  flow, residuals, optics, heads)
    extra, _ = views.render(raw, upsample, decode, fit, sections)
    labels = [k for k, _ in old]+list(views.LABELS)
    pics = [p for _, p in old]+extra
    points = [joint.locate(q, infer) for q in pics]
    original = list(range(len(old)))
    selected = views.choose(pics[:len(old)], extra, points)
    previous = original+[len(old)+j for j in selected['added']]
    pics, pts, info = fill(raw, pics, points, record['baseline']['response'], len(old)+3,
                         infer, flow, solver)
    labels.extend('path-'+str(j+1) for j in range(len(info['steps'])))
    info['protected'] = retain(geometry(pts), info, previous, len(old)+3, solver)
    info['selected'] = info['protected' if protect else 'final']['ids']
    return [(labels[j], pics[j]) for j in info['selected']], info