"""Synthesize new gradient fields using paired clear/thumbnail training patches.

The local texture need not be present in a generator sample. The patch index
uses only the input thumbnail, then candidate-specific contour information.
No high-resolution image is available for the subject at prediction time.
"""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import portrait_joint_envelopes as joint

GRID = (19, 17)


def _normalize(p):
    p = np.asarray(p, np.float32)
    delta = p-p.mean(-1, keepdims=True)
    scale = np.sqrt(64.+np.mean(delta*delta, axis=-1, keepdims=True))
    return delta/scale, scale[..., 0]


def _search(crops, low, target):
    # Four observed cells per side. The central 2x2 cells supply the
    # full-resolution gradients. Look one cell in either direction.
    h, w = GRID
    ctx = sliding_window_view(low, (4, 4), axis=(1, 2))
    query = sliding_window_view(target[6:28, 6:26], (4, 4)).reshape(h*w, 16)
    ref, amp = _normalize(query)
    records = []
    for k in range(h*w):
        row, col = divmod(k, w)
        block = ctx[:, row:row+3, col:col+3].reshape(-1, 16)
        feats, scales = _normalize(block)
        diff = feats-ref[k]
        cost = np.mean(diff**2, axis=1)+.20*np.log(scales/amp[k])**2
        cost += np.mean(diff[:, [5, 6, 9, 10]]**2, axis=1)*.65
        # Keep just one proposed offset from any given training image.
        costs = cost.reshape(-1, 9)
        shift = costs.argmin(1)
        best = costs[np.arange(len(shift)), shift]
        ids = np.argpartition(best, 31)[:32]
        ids = ids[np.lexsort((ids, best[ids]))]
        y, x = np.divmod(shift[ids], 3)
        records.append(np.stack((ids, (y+row+1)*16, (x+col+1)*16), axis=1))
    indices = np.stack(records)
    # Four-pixel cells carry the location of internal contours, including
    # polarity. Keep only this summary until after final local selection.
    fine = np.empty((h*w, 32, 64), np.float32)
    for j, ids in enumerate(indices):
        tiles = np.stack([crops[i, y:y+32, x:x+32] for i, y, x in ids])
        fine[j] = tiles.reshape(32, 8, 4, 8, 4).mean((2, 4)).reshape(32, 64)
    return indices, _normalize(fine)


def _stitch(tiles, weights):
    h, w = GRID
    out = np.zeros((h+1, 16, w+1, 16), np.float32)
    for i in range(2):
        for j in range(2):
            region = tiles[:, 16*i:16*i+16, 16*j:16*j+16]
            part = weights[16*i:16*i+16, 16*j:16*j+16]
            out[i:i+h, :, j:j+w] += (region*part).reshape(h, w, 16, 16).transpose(0, 2, 1, 3)
    return out.reshape(320, 288)


def _reconstruct(dx, dy, tether=.10):
    """Least squares fit to horizontal/vertical increments with a DC penalty."""
    h, w = dx.shape
    if (dy.shape != dx.shape or h%2 or w%2 or min(h, w) < 2 or not 0 < tether <= 10.
            or not np.isfinite(dx).all() or not np.isfinite(dy).all()):
        raise ValueError('Invalid gradient field')
    rhs = np.zeros((h, w), np.float32)
    rhs[:, 1:] += dx[:, :-1]
    rhs[:, :-1] -= dx[:, :-1]
    rhs[1:] += dy[:-1]
    rhs[:-1] -= dy[:-1]
    a = 2.-2.*np.cos(np.pi*np.arange(h)/h)
    b = 2.-2.*np.cos(np.pi*np.arange(w)/w)
    return cv2.idct(cv2.dct(rhs)/np.float32(tether+a[:, None]+b))


def _differences(a):
    return np.diff(a, axis=-1, append=a[..., -1:]), np.diff(a, axis=-2, append=a[..., -1:, :])


class Bank:
    def __init__(self, crops, low, *, preserve=True):
        if (crops.ndim != 3 or not 32 <= len(crops) <= 2048 or crops.shape[1:] != (384, 352)
                or crops.dtype != np.uint8 or low.shape != (len(crops), 24, 22)
                or not np.isfinite(low).all() or low.min() < 0 or low.max() > 255):
            raise ValueError('Expected aligned crops and paired block observations')
        if type(preserve) is not bool:
            raise ValueError('Expected a boolean contour option')
        self.preserve = preserve
        self.crops = crops
        self.low = low

    def index(self, raw):
        if raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
            raise ValueError('Expected 32px observation')
        return Quilt(raw, self.crops, self.low)


class Quilt:
    def __init__(self, raw, crops, low):
        self.raw = raw.copy()
        self.crops = crops
        target = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        self.ids, (self.features, self.scales) = _search(crops, low, target)
        ramp = np.sin((np.arange(32, dtype='f')+.5)*(np.pi/32))**2
        self.window = ramp[:, None]*ramp
        # The last forward difference in each patch does not exist.
        self.wx = self.window.copy()
        self.wx[:, -1] = 0.
        self.wy = self.wx.T

    def render(self, guide, seed, amount=.72):
        if (not joint.CAMERA.contains(self.raw, guide) or not 0. <= amount <= 1.
                or type(seed) is not int or seed < 0):
            raise ValueError('Inconsistent image or sampling controls')
        gray = cv2.cvtColor(guide[joint.ROI], cv2.COLOR_BGR2GRAY).astype('f')
        small = cv2.resize(gray, (72, 80), interpolation=cv2.INTER_AREA)
        tiles = sliding_window_view(small, (8, 8))[::4, ::4].reshape(-1, 64)
        signature, contrast = _normalize(tiles)
        cost = np.mean((self.features-signature[:, None, :])**2, axis=2)
        cost += .17*np.log(self.scales/contrast[:, None])**2
        # Competing training patches with the same coarse observation.
        # A seeded perturbation changes details, not the target intensities.
        rng = np.random.default_rng(seed)
        ix = np.arange(len(cost))
        label = (cost-.045*rng.gumbel(size=cost.shape)).argmin(1)
        ids = self.ids[ix, label]
        source = np.stack([self.crops[i, y:y+32, x:x+32] for i, y, x in ids]).astype('f')
        source *= np.clip(contrast/self.scales[ix, label], .45, 1.75)[:, None, None]
        dx, dy = _differences(source)
        gx, gy = _differences(gray)
        # Subtract the guide gradient only where patches supplied samples.
        conf = np.clip(1.28-.8*cost[ix, label], .25, 1.)[:, None, None]
        ones = np.ones_like(source)*conf
        rx = _stitch(dx*conf, self.wx)-gx*_stitch(ones, self.wx)
        ry = _stitch(dy*conf, self.wy)-gy*_stitch(ones, self.wy)
        residual = _reconstruct(rx, ry)
        delta = 42.*np.tanh(residual/42.)*amount
        draft = guide.copy()
        draft[joint.ROI] = np.rint(guide[joint.ROI].astype('f')+delta[..., None]).clip(0, 255)
        out = joint.project_face(self.raw, guide, draft)
        if not joint.CAMERA.contains(self.raw, out):
            raise ArithmeticError('Changed observation')
        return out, dict(donors=len(set(ids[:, 0].tolist())), cost=float(cost[ix, label].mean()),
                         rms=float(np.mean(delta**2)**.5), seed=seed)


def plans(states, valid, calibration, count=16):
    """Choose joint departures, including coupled tails missing from the pool."""
    from portrait_exterior_support import population
    if type(count) is not int or not 1 <= count <= 24 or not valid:
        raise ValueError('Invalid motion budget')
    center = np.median(states[valid], axis=0)
    core = population(center, calibration)
    radius = np.linalg.norm(states[valid]-center, axis=1)
    # Prefer plausible central parents to far-off generator outliers.
    x = states[valid]
    targets = np.vstack((core, center+(core-center)*1.4))
    targets[:, [0, 4]] = np.maximum(targets[:, [0, 4]], 0.)
    # Use directed axis probes to supplement poorly sampled calibration tails.
    # Carry the rest of a measured residual along instead of pinning all
    # remaining coordinates to the median.
    missing = []
    for axis in range(6):
        for sign in (-1., 1.):
            d = (core-center)*sign
            i = np.argmax(d[:, axis]-.2*np.linalg.norm(d, axis=1))
            y = .42*core[i]+.58*center
            y[axis] = center[axis]+sign*1.6
            if axis in (0, 4):
                y[axis] = max(0., y[axis])
            missing.append(y)
    targets = np.vstack((targets, missing))
    # The measured response in an observation-constrained warp is attenuated.
    offsets = (targets[:, None]-x)*joint.SCALES
    limits = np.array([8., 11., 16., 26., 12., 13.])
    raw = offsets/np.array([.53, .49, .53, .61, .52, .56])
    clipped = np.clip(raw, -limits, limits)
    missed = np.mean(((raw-clipped)/limits)**2, axis=2)
    effort = np.mean((clipped/limits)**2, axis=2)
    cost = missed+.14*effort+.003*radius[None]**2
    parent = cost.argmin(1)
    reachable = np.minimum(cost.min(1), 2.)
    gap = np.mean((targets[:, None]-x)**2, axis=2).min(1)
    tags = np.arange(len(targets))
    out = []
    for j in range(count):
        weight = .40 if j%3 == 2 else .07
        score = gap/(weight+reachable)
        if j%4 == 0:
            # Reserve a quarter of the attempts for the central distribution.
            score[tags >= len(core)] *= .10
        t = score.argmax()
        if score[t] < 1.e-7:
            break
        p = parent[t]
        out.append((valid[p], clipped[t, p], targets[t]))
        gap = np.minimum(gap, np.mean((targets-targets[t])**2, axis=1))
    return out, core


def extend(raw, pictures, points, previous, infer, operator, bank, calibration, *, count=16):
    """Use bank=None for the matched geometry-only ablation."""
    from portrait_elastic_profile import basis, render
    from portrait_exterior_support import select
    from portrait_expression_sampler import graph
    from portrait_path_cover import geometry

    n = len(pictures)
    if (not 1 <= n <= 120 or len(points) != n or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8 or not all(joint.CAMERA.contains(raw, p) for p in pictures)):
        raise ValueError('One thumbnail and a corresponding candidate set required')
    start = geometry(points)
    _, report = graph(pictures, points)
    valid = [j for j, v in enumerate(report['diagnostics']) if v['eligible']]
    requests, targets = plans(start, valid, calibration, count)
    index = bank.index(raw) if bank is not None else None
    pics, marks = list(pictures), list(points)
    fields = {}
    steps = []
    for j, (i, delta, goal) in enumerate(requests):
        if i not in fields:
            fields[i] = basis(points[i])
        pic, grid = render(raw, pictures[i], fields[i], delta, operator)
        texture = None
        if index is not None:
            guide = pic
            pic, texture = index.render(guide, 5719+j)
            if bank.preserve:
                pic = retain(raw, guide, pic)
        try:
            keypoints = joint.locate(pic, infer)
            y = geometry([keypoints])[0]
            graph([pic], [keypoints])
        except ValueError:
            continue
        steps.append(dict(parent=i, probe=j, delta=delta.tolist(), goal=goal.tolist(),
                          actual=y.tolist(), grid=grid.tolist(), texture=texture))
        pics.append(pic)
        marks.append(keypoints)
    _, report = graph(pics, marks)
    ids, trace = select(geometry(marks), targets, report, previous, n, limit=6)
    return pics, marks, dict(**report, prior=list(previous), ids=ids, start=n, steps=steps, trace=trace)


def retain(raw, guide, proposal):
    """Retain existing contours and draw the unexplained texture component.

    Estimate the component parallel to the guide's detail locally. Only
    remove negative transfer, since increasing existing contrast is useful.
    The power cap limits unsupported contrast in smooth skin and shadows.
    """
    for pic in (guide, proposal):
        if not joint.CAMERA.contains(raw, pic):
            raise ValueError('Different block means')

    def smooth(p, sigma=5.):
        return cv2.GaussianBlur(p, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)

    base = cv2.cvtColor(guide[joint.ROI], cv2.COLOR_BGR2GRAY).astype('f')
    change = cv2.cvtColor(proposal[joint.ROI], cv2.COLOR_BGR2GRAY).astype('f')-base
    detail = base-smooth(base, 2.8)
    # Remove coarse illumination errors from an otherwise matched patch.
    change -= smooth(change, 3.2)
    power = smooth(detail*detail)
    loss = np.clip(-smooth(change*detail)/(power+3.), 0., .90)
    novel = change+loss*detail
    energy = smooth(novel*novel)
    gain = np.minimum(1.12, np.sqrt((6.25+.27*power)/(1.+energy)))
    correction = 32.*np.tanh(gain*novel/32.)
    draft = guide.copy()
    draft[joint.ROI] = np.rint(guide[joint.ROI].astype('f')+correction[..., None]).clip(0, 255)
    result = joint.project_face(raw, guide, draft)
    if not joint.CAMERA.contains(raw, result):
        raise ArithmeticError('Detail correction changed the observation')
    return result
