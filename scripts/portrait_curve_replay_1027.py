"""Match eyelid and lip transitions to a single exposure along landmark curves."""
import cv2
import numpy as np

from portrait_echo_1008 import fit
from portrait_eyelid_support import closed_draft, UnsupportedGeometry
from portrait_shape_statistics import locate
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views
from portrait_aligned_novelty_1020 import distinct


def path(scores, offsets):
    """Trace the displacement with a quadratic cost for changes of slope."""
    if (scores.ndim != 2 or not scores.size or offsets.shape != (scores.shape[1],)
            or not np.isfinite(scores).all() or not np.isfinite(offsets).all()):
        raise ValueError('Expected finite scores and displacements')
    local = scores-.0015*offsets**2
    transition = .025*(offsets[:, None]-offsets[None, :])**2
    acc = local[0]
    back = []
    for row in local[1:]:
        z = acc[:, None]-transition
        back.append(z.argmax(0))
        acc = row+z.max(0)
    seq = [acc.argmax()]
    for parent in reversed(back):
        seq.append(parent[seq[-1]])
    return offsets[seq[::-1]]


def curves(pts):
    if pts.shape != (98, 2) or not np.isfinite(pts).all():
        raise ValueError('Expected WFLW landmarks')
    for indices in ((60, 61, 62, 63, 64), (68, 69, 70, 71, 72),
                    (55, 56, 57, 58, 59), (88, 89, 90, 91, 92)):
        points = np.float32(pts[list(indices)])
        axis = points[-1]-points[0]
        length = np.linalg.norm(axis)
        if not 16 < length < 170 or axis[0] < .55*length:
            continue
        u = axis/length
        v = np.array([-u[1], u[0]], 'f')
        t = np.linspace(0, 4, 13)
        line = np.stack([np.interp(t, np.arange(5), z) for z in points.T], 1).astype('f')
        if line.min() < 45 or line.max() > 466:
            continue
        yield line, u, v


def _bands(im):
    if im.dtype != np.uint8 or im.shape != (512, 512, 3):
        raise ValueError('Expected one aligned BGR8 crop')
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype('f')
    layers = [cv2.GaussianBlur(y, (0, 0), s) for s in (1.4, 3.5, 8.)]
    return np.stack([layers[0]-layers[1], layers[1]-layers[2]], -1)


def track(src, guide, points):
    """Compare profiles across the curve while retaining within-eye structure."""
    offsets = np.arange(-12, 13, dtype='f')
    shifts, anchors = [], []
    for line, u, v in curves(points):
        dx, dy = np.meshgrid(np.arange(-6, 7, 3), np.arange(-16, 17))
        delta = dx.reshape(-1, 1)*u+dy.reshape(-1, 1)*v
        grid = line[:, None, :]+delta
        def sample(pic, xy):
            return cv2.remap(pic, np.float32(xy).reshape(-1, len(delta), 2), None,
                             cv2.INTER_LINEAR).reshape(len(line), -1, len(delta), 2)
        a = sample(src, grid[:, None]+offsets[None, :, None, None]*v)
        b = sample(guide, grid)
        norm = np.sqrt(((a*a).mean(2)+.25)*((b*b).mean(2)+.25))
        corr = ((a*b).mean(2)/norm).mean(2)
        best = path(corr, offsets)
        gain = corr[np.arange(len(line)), best.astype(int)+12]-corr[:, 12]
        trust = np.clip(cv2.blur(gain[:, None], (1, 5)).ravel()/.12, 0., 1.)
        shifts.append((best*trust)[:, None]*v)
        anchors.append(line)
    if not anchors:
        return np.zeros((512, 512, 2), 'f')
    y, x = np.indices((128, 128), dtype='f')*4+1.5
    acc = np.zeros((128, 128, 2), 'f')
    total = np.zeros_like(x)
    for line, moves in zip(anchors, shifts):
        for (cx, cy), move in zip(line, moves):
            w = np.exp(-((x-cx)**2+(y-cy)**2)/450.)
            acc += w[..., None]*move
            total += w
    field = cv2.resize(acc/(total[..., None]+.6), (512, 512))
    bound = np.hypot(*[np.linalg.norm(np.diff(field, axis=k), axis=2).max() for k in (0, 1)])
    return field*min(1., .65/max(.001, bound))


def correct(raw, prior, points):
    field = track(_bands(raw), _bands(prior), points)
    y, x = np.indices(raw.shape[:2], dtype='f')
    return cv2.remap(prior, np.stack((x, y), -1)-field, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def propose(raw, prior, points):
    pics = [prior, correct(raw, prior, points)]
    try:
        blink = closed_draft(prior, points)
    except UnsupportedGeometry:
        return pics
    return [*pics, blink, correct(raw, blink, points)]


def choose(raw, pics, detect):
    replay = [fit(raw, p) for p in pics]
    edges = [float(edge_strength(p)) for p in pics]
    different = distinct_views(pics, raw)
    ids = []
    for j in sorted(range(len(pics)), key=lambda j: replay[j]['eye']+replay[j]['train'], reverse=True):
        if (edges[j] >= .9*edges[0] and min(replay[j]['eye'], replay[j]['train']) >= .55
                and all(different(i, j) and distinct(pics[i], pics[j]) for i in ids)
                and detect(pics[j]) >= .32):
            ids.append(j)
    return dict(ids=ids, edge=edges, eye=[r['eye'] for r in replay],
                train=[r['train'] for r in replay])


def infer(raw, prior_fn, landmark_fn, detect):
    prior = prior_fn(raw)
    pics = propose(raw, prior, locate(prior, landmark_fn))
    return pics, choose(raw, pics, detect)


def finish(prior, draft, points, decode):
    """Use generated shading only in the eye sockets, leaving the rest unchanged."""
    if prior.shape != (512, 512, 3) or draft.shape != prior.shape or points.shape != (98, 2):
        raise ValueError('Invalid face or landmarks')
    fixed = decode(draft)
    if fixed.shape != prior.shape or fixed.dtype != np.uint8:
        raise ValueError('Unexpected decoder result')
    y, x = np.indices((512, 512), dtype='f')
    mask = np.zeros_like(x)
    for eye in (points[60:68], points[68:76]):
        cx, cy = eye.mean(0)
        scale = np.clip(np.linalg.norm(eye[4]-eye[0])/64., .6, 1.35)
        r = np.hypot((x-cx)/(72.*scale), (y-cy)/(47.*scale))
        t = np.clip((1.-r)/.42, 0., 1.)
        mask = np.maximum(mask, t*t*(3.-2.*t))
    delta = fixed.astype('f')-draft.astype('f')
    corrected = fixed.astype('f')-cv2.GaussianBlur(delta, (0, 0), 16.)
    out = prior.astype('f')+(corrected-prior)*mask[..., None]
    return np.clip(np.rint(out), 0, 255).astype('uint8')