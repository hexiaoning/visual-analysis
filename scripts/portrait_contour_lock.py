"""Retain distinct expressions when a neural cleanup collapses lip apertures."""
import ctypes
from pathlib import Path

import cv2
import numpy as np

import portrait_joint_envelopes as joint
from portrait_expression_sampler import graph
from portrait_gaze_evidence import measure


class ContourLock:
    def __init__(self, path):
        if not Path(path).is_absolute():
            raise ValueError('Absolute library path required')
        self.dll = ctypes.CDLL(str(Path(path).resolve(strict=True)))
        self.run = self.dll.contour_lock
        flags = ('C_CONTIGUOUS', 'ALIGNED')
        real = np.ctypeslib.ndpointer(np.float64, flags=flags)
        grid = np.ctypeslib.ndpointer(np.float32, flags=flags)
        self.run.argtypes = [real, real, ctypes.c_double, ctypes.c_double, grid, real]
        self.run.restype = ctypes.c_int

    def grid(self, target, decoded, eyes, mouth):
        knots = [np.require(p, np.float64, ['C', 'A']) for p in (target, decoded)]
        if any(p.shape != (98, 2) for p in knots):
            raise ValueError('Need two 98-point shapes')
        samples = np.empty((320, 288, 2), 'f')
        summary = np.empty((4, 3))
        if self.run(*knots, eyes, mouth, samples, summary):
            raise ValueError('Invalid contour mapping')
        if not np.isfinite(summary).all() or not np.isfinite(samples).all():
            raise ArithmeticError('Non-finite contour displacement')
        return samples, summary


def _smooth(field, width):
    return cv2.GaussianBlur(field, (0, 0), width)


def protected_lips(draft, aligned, points):
    """Keep the draft's aperture and adopt only co-oriented fine edges.

    The processed image supplies the rest of the face including both eyes.
    A blurred contour mask permits spatially disjoint control of the mouth.
    """
    mask = np.zeros((512, 512), 'u1')
    cv2.fillPoly(mask, [np.rint(points[76:88]).astype('i')], 255)
    weight = _smooth(cv2.dilate(mask, np.ones((11, 11), 'u1')).astype('f')/255., 3.)
    direct, neural = (p.astype('f') for p in (draft, aligned))
    a = cv2.cvtColor(direct, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(neural, cv2.COLOR_BGR2GRAY)
    # Local phase agreement keeps an extra tooth edge from getting added
    # across a gap in the unprocessed lips.
    high_a, high_b = a-_smooth(a, 1.8), b-_smooth(b, 1.8)
    cross = _smooth(high_a*high_b, 2.5)
    denom = np.sqrt((_smooth(high_a**2, 2.5)+4.)*(_smooth(high_b**2, 2.5)+4.))
    agree = np.clip(cross/denom, 0., 1.)
    proposed = direct+(.65*agree*(high_b-high_a))[..., None]
    return np.clip(np.rint(neural+weight[..., None]*(proposed-neural)), 0., 255.).astype('u1')


def propose(raw, direct, direct_marks, decoded, decoded_marks, proposal, operator):
    eyes = 'eyes' in proposal
    mouth = 'mouth' in proposal
    grid, stats = operator.grid(direct_marks, decoded_marks,
                                .85 if eyes else 0., 1.25 if mouth else 0.)
    draft = decoded.copy()
    draft[joint.ROI] = cv2.remap(decoded, grid, None, cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    aligned = joint.project_face(raw, decoded, draft)
    yield 'contour', aligned, stats
    if mouth:
        preferred = protected_lips(direct, aligned, direct_marks)
        yield 'lips', joint.project_face(raw, aligned, preferred), stats


def choose(states, witnesses, graph_data, previous, sources, limit):
    """Search compatible galleries with at most one correction per decode.

    Each whole witness is scored against a single portrait. No real reference
    is read. Count ties favor fewer redundant corrections.
    """
    x, y = np.asarray(states, float), np.asarray(witnesses, float)
    edge = np.asarray(graph_data['edges'])
    ok = np.asarray([v['eligible'] for v in graph_data['diagnostics']])
    fixed = list(previous)
    count = len(sources)
    n = len(x)
    if (x.shape != (n, 9) or y.ndim != 2 or y.shape[1] != 9 or not len(y)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or edge.shape != (n, n) or edge.dtype != bool or edge.diagonal().any()
            or not np.array_equal(edge.T, edge) or ok.shape != (n,) or ok.dtype != bool
            or not fixed or len(set(fixed)) != len(fixed) or not 0 <= count <= 14
            or any(type(i) is not int or not 0 <= i < n-count or not ok[i] for i in fixed)
            or any(not edge[i, j] for i in fixed for j in fixed if i != j)
            or type(limit) is not int or not 0 <= limit <= 7):
        raise ValueError('Bad contour gallery')
    scale = np.array([1., 1., 1., 1., 1., 1., .65, .35, .45])
    distance = np.mean(((x[:, None]-y)*scale)**2, axis=2)
    choices = {}
    for i, source in enumerate(sources, n-count):
        if ok[i] and edge[i, fixed].all():
            choices.setdefault(source, []).append(i)
    groups = list(choices.values())

    def cost(gap):
        return float(.6*np.mean(gap)+.4*np.max(gap))

    baseline = distance[fixed].min(0)
    best = (cost(baseline), 0, ())

    def visit(j, picked, gap):
        nonlocal best
        best = min(best, (cost(gap), len(picked), picked))
        if len(picked) >= limit:
            return
        for h in range(j, len(groups)):
            for i in groups[h]:
                if all(edge[i, k] for k in picked):
                    new = np.minimum(gap, distance[i])
                    if (new < gap).any():
                        visit(h+1, picked+(i,), new)

    visit(0, (), baseline)
    return fixed+list(best[2]), [cost(baseline), best[0]]


def extend(raw, drafts, draft_pts, direct, refined, clean_pts, clean, infer, operator, *, limit=6):
    """Use only paired hypotheses of the same aligned single observation."""
    n = len(refined)
    split = clean['start']
    if (not 0 < split <= n or direct['start'] != split or direct['prior'] != clean['prior']
            or len(clean['steps']) != n-split or len(clean['steps']) > 7
            or len(clean_pts) != n or len(draft_pts) != len(drafts)
            or any(not np.array_equal(a, b) for a, b in zip(refined[:split], drafts[:split]))
            or len(drafts) < split or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not all(joint.CAMERA.contains(raw, q) for q in [*drafts, *refined])):
        raise ValueError('Expected two branches of one observation')
    pics, points = list(refined), list(clean_pts)
    steps = []
    for i, item in enumerate(clean['steps'], split):
        j = item['source']
        if (not split <= j < len(drafts) or item['proposal'] != direct['steps'][j-split]):
            raise ValueError('Inconsistent branch pairing')
        for mode, q, stats in propose(raw, drafts[j], draft_pts[j], refined[i],
                                      clean_pts[i], item['proposal'], operator):
            if not joint.CAMERA.contains(raw, q):
                raise ArithmeticError('Projection changed input')
            if np.array_equal(q, refined[i]):
                continue
            try:
                m = joint.locate(q, infer)
                joint.frame(m)
                measure(q, m)
            except ValueError:
                continue
            steps.append(dict(decoded=i, direct=j, kind=mode, warp=stats.tolist()))
            pics.append(q)
            points.append(m)
    states, info = graph(pics, points)
    targets = np.array(direct['profiles'])[direct['ids']]
    selected, costs = choose(states, targets, info, clean['ids'], [s['direct'] for s in steps], limit)
    return pics, points, dict(**info, profiles=states.tolist(), start=n, prior=clean['ids'],
                              ids=selected, steps=steps, costs=costs)
