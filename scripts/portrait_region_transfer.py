"""Transfer missed facial configurations between candidates of one observation."""
import ctypes
from pathlib import Path

import numpy as np

import portrait_joint_envelopes as joint
from portrait_expression_sampler import graph, S
from portrait_path_cover import geometry
from portrait_texture_alignment import descriptors


class Transfer:
    def __init__(self, library):
        if not Path(library).is_absolute():
            raise ValueError('Expected an absolute library path')
        self.dll = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        self.plan = self.dll.transfer_plan
        real = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        integer = np.ctypeslib.ndpointer(np.int32, flags=('C_CONTIGUOUS', 'ALIGNED'))
        self.plan.argtypes = [ctypes.c_int, real, real, real, integer, integer,
                              ctypes.c_int, integer, real]
        self.plan.restype = ctypes.c_int

    def proposals(self, states, margins, seams, valid, selected, trials=24):
        x, vis, drift = [np.require(z, np.float64, ['C', 'A']) for z in (states, margins, seams)]
        ok, keep = map(np.asarray, (valid, selected))
        n = x.shape[0] if x.ndim == 2 else 0
        if (not 1 <= n <= 64 or x.shape != (n, 6) or vis.shape != (3, n, n)
                or drift.shape != (2, n, n) or ok.dtype != bool or keep.dtype != bool
                or ok.shape != (n,) or keep.shape != (n,) or type(trials) is not int
                or not 0 <= trials <= 48):
            raise ValueError('Invalid region search dimensions')
        proposal = np.empty((trials, 4), np.int32)
        scores = np.empty((trials, 3))
        found = self.plan(n, x, vis, drift, ok.astype('i'), keep.astype('i'), trials,
                          proposal, scores)
        if found < 0:
            raise ValueError('Invalid region data or retained set')
        return [dict(parents=ids[:3], witness=ids[3], margin=m, seam=s, gain=g)
                for ids, (m, s, g) in zip(proposal[:found].tolist(), scores[:found].tolist())]


def margins(pictures, states):
    # Ratios of the measured signal to each visibility threshold. A value
    # >= 1 in at least one band recovers the pairwise graph decision.
    z = np.asarray(states)
    delta = np.abs(z[:, None]-z)
    tex = np.stack([descriptors(q)[4].reshape(4, -1) for q in pictures])
    e = np.stack([np.mean((tex-t)**2, 2)**.5 for t in tex])
    eyes = e[:, :, :2].min(2)
    pose = np.minimum(delta[:, :, :2].max(2)/.80, eyes/.012)
    gaze = np.minimum(delta[:, :, 6]*S[6]/3., eyes/.018)
    nose = np.minimum(delta[:, :, 2]/.8, e[:, :, 2]/.012)
    lips = np.minimum(delta[:, :, 3:6].max(2)/.76, e[:, :, 3]/.012)
    open_pair = np.minimum(z[:, None, 4], z[None, :, 4])*S[4]/3.
    teeth = np.minimum(np.minimum(delta[:, :, 8]*S[8]/35., open_pair), e[:, :, 3]/.018)
    return np.stack([np.maximum(pose, gaze), nose, np.maximum(lips, teeth)])


def drift(points):
    """Prevent joins between faces with shifted nose bridges or upper lips."""
    p = np.asarray(points, float)
    # Check three nearby landmarks on each side of the corresponding seam.
    def cost(indices):
        t = p[:, indices]
        return np.sqrt(((t[:, None]-t)**2).sum(3).mean(2))/8.
    return np.stack([cost([51, 52, 53, 64, 68, 54]), cost([55, 57, 59, 78, 79, 80])])


def transition(points):
    p = np.median(np.asarray(points, float), axis=0)
    centers, _, v, scale = joint.frame(p)
    y, x = np.mgrid[112:432, 112:400]
    height = (x-centers[0, 0])*v[0]+(y-centers[0, 1])*v[1]
    h = (p-centers[0])@v
    a = .5*(np.max(h[60:76])+np.median(h[55:60]))
    b = .5*(np.max(h[55:60])+np.min(h[76:88]))
    if b-a < 24*scale:
        return None

    def ramp(mid):
        t = np.clip((height-mid)/(24*scale)+.5, 0., 1.)
        return (t*t*(3.-2.*t))[:, :, None]
    return ramp(a), ramp(b)


def compose(raw, parents, bands):
    top, middle, bottom = parents
    upper, lower = bands
    draft = middle.copy()
    roi = joint.ROI
    z = (1-upper)*top[roi]+(upper-lower)*middle[roi]+lower*bottom[roi]
    draft[roi] = np.clip(np.rint(z), 0., 255.).astype('u1')
    return joint.project_face(raw, middle, draft)


def retain(states, old, eligible, edges, start, limit):
    """Greedily lower the measured distance of missed whole faces."""
    x = np.asarray(states, float)
    target = np.flatnonzero(eligible[:start])
    all_gaps = np.mean((x[:, None]-x)**2, 2)
    distances = all_gaps[target]
    keep = list(old)
    gap = distances[:, keep].min(1)
    gains = []
    for _ in range(limit):
        feasible = np.flatnonzero(eligible & edges[:, keep].all(1) & (np.arange(len(x)) >= start))
        if not len(feasible):
            break
        drop = np.maximum(0., gap[:, None]-distances[:, feasible])
        gain = drop.max(0)+drop.mean(0)
        k = int(gain.argmax())
        if gain[k] <= 1.e-9:
            # A sharp, distinct new joint configuration can lie outside
            # the old sample set. Fill any remaining slots by distance to
            # the nearest *whole* retained portrait, after graph checks.
            novelty = all_gaps[feasible][:, keep].min(1)
            k = int(novelty.argmax())
            if novelty[k] <= 1.e-9:
                break
        gains.append(float(gain[k]))
        keep.append(int(feasible[k]))
        gap = np.minimum(gap, distances[:, keep[-1]])
    return keep, gains


def extend(raw, pictures, points, prior, infer, transfer, *, trials=24, limit=6):
    n = len(pictures)
    if (not 1 <= n <= 64 or len(points) != n or not prior
            or any(type(i) is not int or not 0 <= i < n for i in prior)
            or len(set(prior)) != len(prior) or type(limit) is not int or not 0 <= limit <= 12
            or raw.dtype != np.uint8 or raw.shape != (32, 32, 3)
            or not all(joint.CAMERA.contains(raw, q) for q in pictures)):
        raise ValueError('Expected one registered observation and retained indices')
    pics, pts = list(pictures), list(points)
    states, record = graph(pics, pts)
    keep = np.zeros(n, bool)
    keep[prior] = True
    if any(not record['edges'][i][j] for i in prior for j in prior if i != j):
        raise ValueError('Retained versions must be distinct')
    proposals = transfer.proposals(states[:, :6], margins(pics, states), drift(pts),
                                   [t['eligible'] for t in record['diagnostics']], keep, trials)
    accepted = []
    for step in proposals:
        ids = step['parents']
        bands = transition([pts[i] for i in ids])
        if bands is None:
            continue
        q = compose(raw, [pics[i] for i in ids], bands)
        if not joint.CAMERA.contains(raw, q):
            raise ArithmeticError('Regional transfer changed the input')
        try:
            marks = joint.locate(q, infer)
            graph([pics[0], q], [pts[0], marks])
        except ValueError:
            continue
        accepted.append(step)
        pics.append(q)
        pts.append(marks)
    _, result = graph(pics, pts)
    eligible = np.array([t['eligible'] for t in result['diagnostics']])
    ids, gains = retain(geometry(pts), prior, eligible, np.asarray(result['edges']), n, limit)
    return pics, pts, dict(**result, ids=ids, prior=list(prior), start=n, gains=gains,
                           steps=accepted, planned=len(proposals))
