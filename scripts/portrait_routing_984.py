"""Transfer a common ranking rule across independently trained face decoders."""
import numpy as np


def describe(edge, fit, geometry):
    """All entries come from a single observed crop. Column zero is the input."""
    e, f = np.asarray(edge, float), np.asarray(fit, float)
    matrix = np.asarray(geometry['source_to_face'], float)
    if (e.ndim != 1 or e.size < 3 or f.shape != e.shape or matrix.shape != (2, 3)
            or not np.isfinite(matrix).all() or np.linalg.norm(matrix[0, :2]) == 0
            or not np.isfinite([e, f]).all() or (e < 0.).any()):
        raise ValueError("Expected aligned edge and gradient measurements")
    log_edge = np.log(np.maximum(e, .001))
    gain = log_edge[1:]-log_edge[0]
    change = np.sqrt(np.maximum(0., 1.-f[1:]))
    # Interactions allow the preferred amount of change to depend on blur.
    context = np.array([1., log_edge[0], np.log(np.linalg.norm(matrix[0, :2])+.001),
                        geometry['score'], geometry['observed_fraction'], gain[0], change[0]])
    if not np.isfinite(context).all():
        raise ValueError("Nonfinite crop features")
    terms = np.column_stack([gain, change, gain**2, change**2, gain*change,
                             abs(gain-gain[0]), abs(change-change[0])])
    return ((terms-terms[:1])[:, :, None]*context).reshape(len(gain), -1)


def calibrate(x, hits):
    """Group-weighted ridge regression on utility relative to a fixed anchor."""
    x, hits = np.asarray(x, float), np.asarray(hits)
    if (x.ndim != 3 or not len(x) or x.shape[1] < 2 or x.shape[2] != 49
            or hits.shape != (*x.shape[:2], 4) or hits.dtype != np.bool_
            or not np.isfinite(x).all() or np.any(x[:, 0])):
        raise ValueError("Invalid candidate calibration")
    reward = hits.sum(2)+2.*hits.any(2)
    delta = reward-reward[:, :1]
    # Normalize within each image to avoid a few extreme candidates dominating.
    weight = (1.+np.mean(delta**2, axis=1))**-.5
    a = (x*weight[:, None, None]).reshape(-1, 49)
    b = (delta*weight[:, None]).ravel()
    scale = np.maximum(np.sqrt(np.mean(a*a, axis=0)), .005)
    z = a/scale
    return np.linalg.solve(z.T@z+.25*len(z)*np.eye(49), z.T@b)/scale


def choose(x, weights, edge, fit, protected=()):
    """Return zero-based candidate indices, excluding the source."""
    x, weights = np.asarray(x, float), np.asarray(weights, float)
    edge, fit = np.asarray(edge, float), np.asarray(fit, float)
    if (x.ndim != 2 or x.shape != (len(edge), 49) or weights.shape != (49,)
            or edge.ndim != 1 or not len(edge) or fit.shape != edge.shape
            or not np.isfinite([edge, fit]).all() or not np.isfinite(x).all()
            or not np.isfinite(weights).all()):
        raise ValueError("Invalid ranking query")
    return _pick(x@weights, edge, fit, protected, .55, .10)


def _pick(score, edge, fit, protected, floor, margin):
    if protected:
        if (len(set(protected)) != len(protected) or len(protected) < 2
                or any(type(i) is not int or not 0 <= i < len(edge) for i in protected)):
            raise ValueError("Expected a previously verified distinct set")
        return list(protected)
    allowed = (fit >= floor) & (edge >= .90*edge[0]) & (edge <= 2.*edge[0])
    allowed[0] = True
    score[0] += margin
    return [int(np.argmax(np.where(allowed, score, -np.inf)))]


def signature(edge, fit, geo):
    """Fixed ordering: input, anchor, then 24 other local decodes."""
    describe(edge, fit, geo)
    e, f = np.asarray(edge, float), np.asarray(fit, float)
    if e.size != 26 or e.min() <= 0:
        raise ValueError("Expected 25 local candidates")
    scale = np.linalg.norm(np.asarray(geo["source_to_face"])[0, :2])
    return np.array([np.log(scale), geo["score"], geo["observed_fraction"],
                     np.log(e[0]), np.log(e[1]/e[0]), f[1],
                     np.log(e[2:]/e[1]).mean(), f[2:].mean()-f[1]])


def train_local(signals, hits):
    signals, hits = np.asarray(signals, float), np.asarray(hits)
    if (signals.ndim != 2 or signals.shape[1] != 8 or len(signals) < 2
            or not np.isfinite(signals).all() or hits.dtype != np.bool_
            or hits.shape != (len(signals), 25, 4)):
        raise ValueError("Expected aligned calibration data")
    gain = hits.sum(2)+2.*hits.any(2)
    return signals.copy(), np.maximum(signals.std(0), .001), gain-gain[:, :1]


def route_local(signal, model, edge, fit, protected=()):
    samples, scale, gain = model
    q = np.asarray(signal, float)
    e, f = np.asarray(edge, float), np.asarray(fit, float)
    if (q.shape != (8,) or not np.isfinite(q).all() or e.ndim != 1
            or len(e) < 25 or f.shape != e.shape or not np.isfinite([e, f]).all()):
        raise ValueError("Invalid local query")
    delta = np.minimum(((samples-q)/scale)**2, 9.)
    weight = np.exp(-2.*delta.mean(1))
    score = np.full(len(e), -np.inf)
    score[:25] = weight@gain/(weight.sum()+1.)
    return _pick(score, e, f, protected, .95, 0.)