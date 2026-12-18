"""Evaluate the same low-resolution observation in several reversible face charts."""
from pathlib import Path
import ctypes

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import locate

CAMERA = BlockMeanCamera(16)
# Width, change of width down the face, vertical scale, extra vertical offset,
# horizontal shear, rotation (radians). None depend on a hidden reference.
VIEWS = ((1.095, -.080, .960, -4., .035, .047),
         (.905, .080, 1.040, 4., -.035, -.047),
         (1.015, .124, .942, 8., -.045, .072),
         (.985, -.124, 1.058, -8., .045, -.072))
LABELS = tuple(f'{method}-{j+1}' for method in ('mapped', 'registered')
               for j in range(len(VIEWS)))+('consensus', 'detail')


class Sections:
    def __init__(self, dll):
        if not Path(dll).is_absolute():
            raise ValueError('An absolute native library path is required')
        self.lib = ctypes.CDLL(str(Path(dll).resolve(strict=True)))
        self.evaluate = self.lib.section_maps
        src = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        dst = np.ctypeslib.ndpointer(np.float32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        self.evaluate.argtypes = [src, dst, dst, dst]
        self.evaluate.restype = ctypes.c_int

    def maps(self, view):
        data = np.require(view, dtype=np.float64, requirements=['C', 'A'])
        if data.shape != (6,):
            raise ValueError('Expected six chart parameters')
        f, b = [np.empty((512, 512, 2), 'f') for _ in range(2)]
        w = np.empty((512, 512), 'f')
        if self.evaluate(data, f, b, w):
            raise ValueError('Outside supported chart range')
        return f, b, w


def _check(raw):
    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('One BGR8 32-pixel observation required')


def _bgr(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _project(raw, candidate):
    z = CAMERA.project_smooth(raw, _bgr(candidate))
    if not CAMERA.contains(raw, z):
        raise ArithmeticError('Changed camera observation')
    return z


def consensus(raw, frames):
    """Estimate a robust center and locally borrow one coherent residual.

    Weights are based on disagreement on an intermediate scale. The detail
    version picks an existing neighborhood, not the largest value at each pixel.
    """
    _check(raw)
    if len(frames) != 4 or not all(CAMERA.contains(raw, q) for q in frames):
        raise ValueError('Expected four matching optical reconstructions')
    f = np.float32(frames)
    blur = lambda q, sigma: cv2.GaussianBlur(q, (0, 0), sigma)
    g = np.stack([cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in f])
    mid = np.stack([blur(q, 1.6)-blur(q, 7.) for q in g])
    high = np.stack([q-blur(q, 1.6) for q in g])
    common = np.median(mid, axis=0)
    cost = np.stack([blur((q-common)**2, 6.) for q in mid])
    weights = 1./(cost+16.)
    weights /= weights.sum(0)
    center = (weights[..., None]*f).sum(0)
    # Penalize a sharp but displaced boundary. Feather patch decisions
    # so that changing the selected source doesn't leave a visible seam.
    power = np.stack([blur(q*q, 6.) for q in high])
    best = ((power+2.)/(cost+22.)).argmax(0)
    local = np.stack([blur(np.float32(best == j), 5.) for j in range(4)])
    source = (local[..., None]*f).sum(0)
    enhanced = source-blur(source-center, 3.2)
    return _project(raw, center), _project(raw, enhanced)


def render(raw, upsample, decode, fit, sections):
    from portrait_detail_branches import restore

    _check(raw)
    guide = restore(raw, upsample)
    mapped, registered, residual = [], [], []
    for view in VIEWS:
        f, b, weight = sections.maps(view)
        x = cv2.remap(guide, b, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        pred = decode(x)
        if pred.shape != guide.shape or pred.dtype != np.uint8:
            raise ValueError('Unexpected BGR8 decoder output')
        restored = cv2.remap(pred, f, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        target = _bgr(guide+weight[..., None]*(restored.astype('f')-guide))
        fitted, diag = fit.register(raw, target)
        mapped.append(_project(raw, target))
        registered.append(_project(raw, fitted))
        residual.append(diag)
    return mapped+registered+list(consensus(raw, registered)), residual


def choose(base, extra, landmarks, *, limit=3):
    """Cover the new views that are poorly represented in the old selection."""
    from portrait_expression_sampler import graph
    from portrait_texture_alignment import descriptors
    old = len(base)
    images = list(base)+list(extra)
    points = np.asarray(landmarks, np.float32)
    if (old == 0 or len(extra) != len(LABELS) or type(limit) is not int or not 0 <= limit <= 3
            or points.shape != (len(images), 98, 2) or not np.isfinite(points).all()):
        raise ValueError('Missing views, measured geometry or unsupported budget')
    raw = CAMERA.forward(images[0])
    _check(raw)
    if not all(CAMERA.contains(raw, q) for q in images):
        raise ValueError('Unrelated observation')
    states, rec = graph(images, points)
    # State and texture are taken from a single measured image. Differences
    # in one cannot mask a poor match in the other.
    shape = states[:, :6]
    delta = np.sqrt(np.mean((shape[:, None]-shape)**2, 2))
    band = np.stack([descriptors(p)[4] for p in images])
    texture = np.sqrt(np.mean((band[:, None]-band)**2, 2))
    gap = np.maximum(delta/.5, texture/.05)
    ok = [i for i in range(old, len(images)) if rec['diagnostics'][i]['eligible']]
    edges = np.asarray(rec['edges'])
    ids = list(range(old))
    trace = []
    if ok:
        demand = gap[ok]
        best = demand[:, ids].min(1)
        def cost(distance):
            return float(.6*distance.mean()+.4*np.mean(distance**4)**.25)
        trace.append(cost(best))
        for _ in range(limit):
            objective = [(cost(np.minimum(best, demand[:, i])), i)
                         for i in ok if edges[i, ids].all()]
            if not objective:
                break
            value, winner = min(objective)
            if value >= trace[-1]-1.e-6:
                break
            ids.append(winner)
            best = np.minimum(best, demand[:, winner])
            trace.append(value)
    return dict(added=[i-old for i in ids[old:]], size=old, trace=trace, **rec)


def predict(raw, upsample, decode, fit, infer, cover, aperture, flow, residuals,
            optics, heads, sections):
    import portrait_optical_layers as optical
    _check(raw)
    prior, _ = optical.predict(raw, upsample, decode, fit, infer, cover, aperture,
                               flow, residuals, optics, heads)
    base = [p for _, p in prior]
    extra, diagnostics = render(raw, upsample, decode, fit, sections)
    pts = [locate(p, infer) for p in base+extra]
    info = choose(base, extra, pts)
    return prior+[(LABELS[j], extra[j]) for j in info['added']], dict(fit=diagnostics, **info)
