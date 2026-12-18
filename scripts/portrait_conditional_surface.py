"""Local appearance modes conditioned on the measured block means of one face."""
import ctypes
from pathlib import Path

import cv2
import numpy as np

import portrait_joint_envelopes as joint
from portrait_expression_sampler import graph
from portrait_gaze_evidence import measure, S

# A paired eye sample uses both patches of the same training example.
# (canonical height, width, corner span, start point, end point)
PARTS = ((64, 96, 48., 60, 64), (64, 96, 48., 68, 72), (112, 176, 112., 76, 82))


class Surface:
    def __init__(self, library):
        if not Path(library).is_absolute():
            raise ValueError('Absolute library path required')
        self.dll = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        array = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        self.solve = self.dll.surface_condition
        self.solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               array, ctypes.c_double, array, array]
        self.solve.restype = ctypes.c_int

    def condition(self, observations, seeds, noise):
        a, w = [np.require(t, np.float64, ['C', 'A']) for t in (observations, seeds)]
        if a.ndim != 2 or w.ndim != 2 or a.shape[0] != w.shape[1]:
            raise ValueError('Invalid surface dimensions')
        out = np.empty_like(w)
        if self.solve(*a.shape, len(w), a, noise, w, out):
            raise ValueError('Invalid surface observations or coefficients')
        if not np.isfinite(out).all() or not np.allclose(out.sum(1), 1., rtol=0., atol=2.e-7):
            raise ArithmeticError('Surface normalization failed')
        return out


def chart(points, part):
    """Similarity transform from the canonical plane into this portrait."""
    h, w, span, left, right = PARTS[part]
    a, b = np.asarray(points, float)[[left, right]]
    u = (b-a)/span
    if not .43 <= np.linalg.norm(u) <= 1.56 or u[0] <= .7*np.linalg.norm(u):
        raise ValueError('Unreliable facial frame')
    v = np.array([-u[1], u[0]])
    center = (a+b)*.5
    if part == 2:
        # The mouth corners can be considerably above the inner lip center.
        inner = np.mean(np.asarray(points)[88:96], axis=0)
        center += v*np.clip((inner-center)@v/(v@v), -18., 18.)
    return np.column_stack([u, v, center-u*(w-1)*.5-v*(h-1)*.5])


def sample(pic, points):
    """Record centered luminance, without background or full faces."""
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    planes = []
    for k, (h, w, *_) in enumerate(PARTS):
        plane = cv2.warpAffine(gray, chart(points, k), (w, h),
                               flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT_101).astype('f')
        if plane.std() < 6.:
            raise ValueError('Low contrast training region')
        planes.append((plane-plane.mean())/plane.std())
    return planes, measure(pic, points)*S


def strata(tags, oral):
    """Disjoint expression modes, in landmark units and luminance levels."""
    t = np.asarray(tags, float)
    if t.ndim != 2 or t.shape[1] != 9 or not np.isfinite(t).all():
        raise ValueError('Invalid expression measurements')
    if oral:
        gap, bright = t[:, 4], t[:, 8]
        return np.select([gap <= 2., (gap >= 12.) & (bright >= 32.), bright >= 32.],
                         [0, 3, 2], default=1)
    height, gaze = t[:, 0], t[:, 6]
    return np.select([height < 10., height > 15., gaze < 0.], [0, 3, 1], default=2)


def _patch(anchor, points, bank, part):
    """Render training columns in the query frame before applying the camera."""
    h, w, _, _, _ = PARTS[part]
    if bank.ndim != 3 or bank.shape[1:] != (h, w) or not np.isfinite(bank).all():
        raise ValueError('Bad surface training patches')
    forward = chart(points, part)
    corners = np.array([[a, b, 1.] for a in (0, w) for b in (0, h)])@forward.T
    x0, y0 = np.maximum(np.floor(corners.min(0)/16).astype(int), 7)
    x1, y1 = np.minimum(np.ceil(corners.max(0)/16).astype(int), (25, 27))
    if x0 >= x1 or y0 >= y1:
        raise ValueError('Patch outside the face')
    roi = np.s_[16*y0:16*y1, 16*x0:16*x1]
    inv = cv2.invertAffineTransform(forward)
    inv[:, 2] += inv[:, :2]@[16*x0, 16*y0]
    y, x = np.indices(anchor[roi].shape)
    a, b = (inv@np.stack([x, y, np.ones_like(x)]).reshape(3, -1)).reshape(2, *x.shape)
    radius = np.hypot((a-(w-1)/2.)/(w*.49), (b-(h-1)/2.)/(h*.49))
    weight = np.clip((1.-radius)/.32, 0., 1.)
    weight = np.float32(weight*weight*(3.-2.*weight))
    if weight.sum() < 80.:
        raise ValueError('Insufficient patch support')
    ref = anchor[roi]
    avg = np.sum(ref*weight)/weight.sum()
    sigma = np.clip(np.sqrt(np.sum((ref-avg)**2*weight)/weight.sum()), 14., 65.)
    maps = cv2.convertMaps(a.astype('f'), b.astype('f'), cv2.CV_16SC2)
    images = np.stack([cv2.remap(np.float32(u), *maps, interpolation=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REFLECT_101) for u in bank])
    # Match each example to the local exposure of the base, not its skin tone.
    means = (images*weight).sum((1, 2), keepdims=True)/weight.sum()
    images -= means
    scale = np.sqrt((images**2*weight).sum((1, 2), keepdims=True)/weight.sum())
    images *= sigma/np.maximum(.5, scale)
    images += avg-ref
    images *= weight
    return roi, images


def _coefficients(observations, solver, noise):
    n = len(observations)
    norm = np.mean(observations**2, axis=1)
    # Start from two different empirically sharp deviations, then condition
    # them in the common covariance of the mode. The signs are not probabilities.
    i = int(norm.argmin())
    subset = np.argsort(norm, kind='stable')[:max(2, n//3)]
    j = subset[np.argmax(np.sum((observations[subset]-observations[i])**2, 1))]
    initial = np.full((2, n), .24/n)
    initial[0, i] += .76
    initial[1, j] += .76
    result = solver.condition(observations, initial, noise)
    return result, initial


def surfaces(pic, points, bank, solver, oral):
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    mode = strata(bank['tags'], oral)
    if any(len(bank['part'+str(i)]) != len(mode) for i in range(3)):
        raise ValueError('Misaligned surface bank')
    columns = (2,) if oral else (0, 1)
    variants = []
    for label in range(4):
        members = np.flatnonzero(mode == label)
        if len(members) < 8:
            continue
        # Uniform thinning avoids choosing by test appearance.
        ids = members[np.linspace(0, len(members)-1, min(72, len(members)), dtype=int)]
        pieces = []
        residual = np.zeros((len(ids), 32, 32), 'f')
        for part in columns:
            roi, delta = _patch(gray, points, bank['part'+str(part)][ids], part)
            pieces.append((roi, delta))
            n, h, w = delta.shape
            region = tuple(slice(t.start//16, t.stop//16) for t in roi)
            residual[(slice(None),)+region] += delta.reshape(n, h//16, 16, w//16, 16).mean((2, 4))
        obs = residual[:, np.any(residual != 0., axis=0)]
        final, seeds = _coefficients(obs, solver, 6.)
        for j, weights in enumerate(final):
            edit = np.zeros_like(gray)
            for roi, delta in pieces:
                edit[roi] += np.einsum('i,ijk->jk', weights.astype('f'), delta)
            variants.append((edit, dict(mode=label, draw=j, count=len(ids),
                initial=float(np.linalg.norm(seeds[j]@obs)), final=float(np.linalg.norm(weights@obs)),
                peak=float(np.max(np.abs(weights))))))
    return variants

def apply(raw, anchor, change, gain):
    if (change.shape != (512, 512) or not np.isfinite(change).all()
            or not 0 < gain <= 1.25):
        raise ValueError('Invalid luminance edit')
    draft = np.clip(np.rint(anchor+gain*change[..., None]), 0., 255.).astype('u1')
    projected = joint.project_face(raw, anchor, draft)
    if not joint.CAMERA.contains(raw, projected):
        raise ArithmeticError('Changed block means')
    return projected


def generate(raw, anchor, points, bank, solver):
    if not joint.CAMERA.contains(raw, anchor):
        raise ValueError('Incompatible surface anchor')
    eyes = surfaces(anchor, points, bank, solver, False)
    mouth = surfaces(anchor, points, bank, solver, True)
    output = []
    for regions, key in ((mouth, 'mouth'), (eyes, 'eyes')):
        for field, info in regions:
            output.append((apply(raw, anchor, field, .95), {key: info}))
    for (a, e), (b, m) in zip(eyes, reversed(mouth)):
        output.append((apply(raw, anchor, a+b, .90), dict(eyes=e, mouth=m)))
    return output


def choose(states, info, previous, start, limit):
    z = np.asarray(states, float)
    edges = np.asarray(info['edges'])
    good = np.asarray([v['eligible'] for v in info['diagnostics']])
    if (z.ndim != 2 or z.shape[1] != 9 or not np.isfinite(z).all()
            or not 1 <= start <= len(z) or edges.shape != (len(z), len(z))
            or edges.dtype != bool or good.shape != (len(z),) or good.dtype != bool
            or not np.array_equal(edges, edges.T) or edges.diagonal().any()
            or type(limit) is not int or not 0 <= limit <= 16 or not previous
            or len(set(previous)) != len(previous)
            or any(type(i) is not int or not 0 <= i < start or not good[i] for i in previous)
            or any(not edges[i, j] for i in previous for j in previous if i != j)):
        raise ValueError('Invalid surface gallery')
    keep = list(previous)
    # Only measured configurations can expand the gallery. Prefer gaps
    # capturing lip separation, tooth contrast, pupil position and lids.
    delta = (z[:, None]-z)*[1., .4, .4, .6, 1., .6, .65, .25, .55]
    dist = np.sqrt(np.mean(np.minimum(delta**2, 4.), axis=-1))
    for _ in range(limit):
        options = np.flatnonzero(good & edges[:, keep].all(1) & (np.arange(len(z)) >= start))
        if not len(options):
            break
        keep.append(int(options[dist[options][:, keep].min(1).argmax()]))
    return keep


def extend(raw, pictures, points, previous, parent, infer, bank, solver, *, limit=6):
    n = len(pictures)
    if (not 1 <= n <= 128 or not 0 <= parent < n or len(points) != n
            or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not all(joint.CAMERA.contains(raw, q) for q in pictures)):
        raise ValueError('Incompatible surface inputs')
    pics, pts = list(pictures), list(points)
    accepted = []
    for q, note in generate(raw, pics[parent], pts[parent], bank, solver):
        try:
            mark = joint.locate(q, infer)
            joint.frame(mark)
            measure(q, mark)
        except ValueError:
            continue
        pics.append(q)
        pts.append(mark)
        accepted.append(note)
    states, info = graph(pics, pts)
    ids = choose(states, info, previous, n, limit)
    return pics, pts, dict(**info, ids=ids, prior=list(previous), start=n,
                           parent=parent, steps=accepted, profiles=states.tolist())
