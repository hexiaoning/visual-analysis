"""Measured six-axis face changes from a single aligned 32px block observation."""
import ctypes
import numpy as np
import cv2

from portrait_phase_correction import ROI, project_face
from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import frame, locate, measurements
from portrait_shape_atlas import SCALES

CAMERA = BlockMeanCamera(16)


class Flow:
    def __init__(self, dll):
        self.library = ctypes.CDLL(str(dll))
        self.kernel = self.library.JointFlow
        data = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        grid = np.ctypeslib.ndpointer(np.float32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        self.kernel.argtypes = [data, data, grid]
        self.kernel.restype = ctypes.c_double

    def grid(self, points, controls):
        xy = np.require(points, dtype=np.float64, requirements=['C', 'A'])
        u = np.require(controls, dtype=np.float64, requirements=['C', 'A'])
        frame(xy)
        if u.shape != (6,) or not (np.abs(u) <= 1.).all():
            raise ValueError('Expected six bounded velocities')
        grid = np.empty((320, 288, 2), np.float32)
        det = self.kernel(xy, u, grid)
        if not det > 0.:
            raise ValueError('Unreliable inverse face map')
        return grid, det


def calibrate(errors):
    """Construct directions from *paired* six-dimensional residuals, offline."""
    e = np.asarray(errors, float)
    if e.ndim != 2 or e.shape[1] != 6 or len(e) < 12 or not np.isfinite(e).all():
        raise ValueError('Need separate training residuals')
    z = np.clip(e/SCALES, -2., 2.)
    bias = np.median(z, axis=0)
    # Equal sampling of signed departures around a partially pooled bias.
    # Include actual joint errors so a skewed marginal is not discarded.
    return np.vstack((z, .65*bias+.82*(z-bias), .65*bias-.82*(z-bias)))


def directions(targets, available, count):
    """Greedy squared-distance coverage with a fourth moment tail penalty."""
    a, b = np.asarray(targets, float), np.asarray(available, float)
    if (a.ndim != 2 or a.shape[1] != 6 or b.ndim != 2 or b.shape[1] != 6
            or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all()
            or type(count) is not int or not 1 <= count <= len(a)):
        raise ValueError('Invalid geometric support')
    nearest = ((a[:, None]-b)**2).mean(2).min(1)
    mutual = ((a[:, None]-a)**2).mean(2)
    used = []
    for _ in range(count):
        cost = np.minimum(nearest, mutual)
        loss = cost.mean(1)+.6*np.sqrt(np.mean(cost**2, axis=1))
        loss[used] = np.inf
        j = int(loss.argmin())
        nearest = cost[j]
        used.append(j)
    return a[used]


def solve(jac, delta):
    """Regularized least squares with box constraints on the six controls."""
    jac, delta = np.asarray(jac, float), np.asarray(delta, float)
    if (jac.shape != (6, 6) or delta.shape != (6,)
            or not np.isfinite(jac).all() or not np.isfinite(delta).all()):
        raise ValueError('Invalid local response')
    h = jac.T@jac+.045*np.eye(6)
    rhs = jac.T@delta
    x = np.zeros(6)
    for _ in range(32):
        previous = x.copy()
        for j in range(6):
            x[j] = np.clip(x[j]+(rhs[j]-h[j]@x)/h[j, j], -1., 1.)
        if abs(x-previous).max() < 1.e-7:
            break
    return x


# Large slopes can stretch irises and teeth even when geometric orientation is preserved.
LIMITS = np.array([.29, .57, .53, .63, .38, .52])


def bounded(jac, delta):
    # Solve in units of the available motion. A post-hoc component clamp
    # would ignore compensating changes in the other five coordinates.
    return LIMITS*solve(jac*LIMITS, delta)


def augment(raw, base, points, infer, flow, targets, *, probes=None):
    p = np.asarray(points, float)
    if not CAMERA.contains(raw, base) or raw.shape != (32, 32, 3):
        raise ValueError('Inconsistent portrait observation')
    anchor = measurements(p)/SCALES
    drafts, marks, details, responses = [], [], [], []

    def probe(u, tag):
        minimum = .55 if tag == 'joint' else .23
        # The sensor projection and detector can both suppress motions.
        # Measure after both operations, always resampling the same source.
        for _ in range(5):
            grid, area = flow.grid(p, u)
            if area >= minimum:
                break
            u = u*.75
        if area < minimum:
            raise ArithmeticError('Excessive local compression')
        w = base.copy()
        w[ROI] = cv2.remap(base, grid, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        pic = project_face(raw, base, w)
        if not CAMERA.contains(raw, pic):
            raise ArithmeticError('Block observation changed')
        q = locate(pic, infer)
        diff = measurements(q)/SCALES-anchor
        drafts.append(pic)
        marks.append(q)
        responses.append(diff)
        details.append(dict(tag=tag, control=u.tolist(), min_det=area, response=diff.tolist()))
        return u, diff

    if probes is None:
        for v in .78*np.eye(6):
            probe(v, 'probe')
            probe(-v, 'probe')
    else:
        # Allow the ablation harness to reuse exact renders of the same probes.
        drafts, marks, details = [list(rows) for rows in probes]
        if not len(drafts) == len(marks) == len(details) == 12:
            raise ValueError('Incomplete probe set')
        responses = [measurements(np.asarray(q))/SCALES-anchor for q in marks]
    cols = []
    for i in range(6):
        j = i*2
        a, b = [np.asarray(row['control']) for row in details[j:j+2]]
        cols.append((responses[j]-responses[j+1])/(a[i]-b[i]))
    jac = np.stack(cols, 1)
    goals = directions(targets, [np.zeros(6), *responses], 12)
    for goal in goals:
        probe(bounded(jac, goal), 'joint')
    return drafts, marks, dict(trials=details, response=jac.tolist(), goals=goals.tolist())


def select(goals, measured, eligible, edges, prior, start, limit=5):
    """Preserve existing outputs and require each addition to cover a new region."""
    x = np.asarray(measured, float)
    ok = np.asarray(eligible)
    edges = np.asarray(edges)
    y = np.asarray(goals, float)
    n = len(x)
    if (x.shape != (n, 6) or y.ndim != 2 or not len(y) or y.shape[1] != 6
            or not np.isfinite(x).all() or not np.isfinite(y).all() or ok.dtype != bool
            or ok.shape != (n,) or edges.shape != (n, n) or edges.dtype != bool
            or not np.array_equal(edges, edges.T) or edges.diagonal().any()
            or type(start) is not int or not 0 < start <= n or type(limit) is not int
            or not 0 <= limit <= 24 or not prior or len(set(prior)) != len(prior)
            or any(type(j) is not int or not 0 <= j < start or not ok[j]
                   or any(not edges[j, k] for k in prior if j != k and type(k) is int
                          and 0 <= k < start) for j in prior)):
        raise ValueError('Invalid selection constraints')
    ids = list(prior)
    costs = np.mean((x[:, None]-y)**2, axis=2)
    def loss(a):
        return float(a.mean()+.60*np.sqrt(np.mean(a**2)))
    nearest = costs[ids].min(0)
    trace = [loss(nearest)]
    for _ in range(limit):
        options = [(loss(np.minimum(nearest, costs[j])), j) for j in range(start, n)
                   if ok[j] and edges[j, ids].all()]
        if not options:
            break
        next_loss, j = min(options)
        if next_loss >= trace[-1]-.00001:
            break
        nearest = np.minimum(nearest, costs[j])
        ids.append(j)
        trace.append(next_loss)
    return ids, trace


def expand(raw, pics, record, infer, flow, residuals, *, probes=None):
    from portrait_expression_sampler import graph
    pts = np.asarray(record['points'], np.float32)
    if (len(pics) != 35 or pts.shape != (35, 98, 2)
            or not all(CAMERA.contains(raw, p) for p in pics)):
        raise ValueError('Expected the existing 35 matching proposals')
    prior = record['ids']
    center = np.mean([measurements(pts[i])/SCALES for i in (3, 4)], 0)
    targets = calibrate(residuals)+center
    parent = 3
    new, marks, report = augment(raw, pics[parent], pts[parent], infer, flow,
                                 targets-measurements(pts[parent])/SCALES, probes=probes)
    out = list(pics)+new
    points = list(pts)+marks
    states, rec = graph(out, points)
    ids, trace = select(targets, states[:, :6], [r['eligible'] for r in rec['diagnostics']],
                        rec['edges'], prior, len(pics)+12)
    return out, dict(**report, **rec, ids=ids, trace=trace, prior=prior,
                     points=np.asarray(points).tolist(), targets=targets.tolist())


def predict(raw, upsample, decode, fit, infer, cover, aperture, flow, residuals):
    from portrait_eyelid_support import first_pass
    import portrait_partial_aperture as lids
    drafts, names, record = first_pass(raw, upsample, decode, fit, infer, cover)
    pics, rec = lids.expand(raw, drafts, record, infer, aperture)
    out, result = expand(raw, pics, rec, infer, flow, residuals)
    labels = list(names)+[f'partial-{i}-{j}' for i in lids.PARENTS for j in range(len(lids.MODES))]
    labels.extend(f'{t["tag"]}-{i+1}' for i, t in enumerate(result['trials']))
    return [(labels[i], out[i]) for i in result['ids']], result
