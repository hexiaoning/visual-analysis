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


def lip_polygon(points):
    """Store just the normalized outer and inner lip contours for training."""
    transform = cv2.invertAffineTransform(chart(points, 2))
    return cv2.transform(np.float32(points[76:96])[None], transform)[0]


def _lip_masks(contours, mapping, size):
    out = []
    for pts in contours:
        patch = np.zeros(size, np.float32)
        hull = cv2.transform(np.float32(pts)[None], mapping)[0]
        cv2.fillPoly(patch, [np.rint(hull).astype('i')], 1.)
        out.append(cv2.GaussianBlur(patch, (0, 0), 2.2))
    return np.stack(out)


def _patch(anchor, points, bank, part, contours=None):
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
    # Keep nasal edges and the brow out of neighboring training patches.
    # For smiles the mouth center sits below the line joining its corners.
    u = a-(w-1)/2.
    v = b-(h-1)/2.
    if part == 2:
        corner = np.asarray(points)[76]-np.array([16*x0, 16*y0])
        bend = np.clip(inv[1]@np.r_[corner, 1.]-(h-1)/2., -13., 13.)
        v -= bend*np.minimum(1., (u/56.)**2)
        radius = np.hypot(u/79., v/35.)
    else:
        radius = np.hypot(u/39., v/20.)
    weight = np.clip((1.-radius)/.39, 0., 1.)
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
    images += avg
    if part == 2:
        if contours is None or contours.shape != (len(bank), 20, 2) or not np.isfinite(contours).all():
            raise ValueError('Missing lip outlines')
        transform = cv2.invertAffineTransform(inv)
        inside = _lip_masks(contours[:, :12], transform, ref.shape)
        # For a moving lip boundary old lip pixels may now represent skin.
        # Remove example texture there, only allowing a smooth fill under
        # the previous lip. Elsewhere use the anchor's own skin unchanged.
        original = _lip_masks(lip_polygon(points)[None, :12], transform, ref.shape)[0]
        for i, layer in enumerate(images):
            fill = cv2.GaussianBlur(layer, (0, 0), 5.)
            layer[:] = inside[i]*layer+(1.-inside[i])*(original*fill+(1.-original)*ref)
    images -= ref
    images *= weight
    return roi, images


def _coefficients(observations, solver, noise, sharpness):
    n = len(observations)
    norm = np.mean(observations**2, axis=1)
    # Start from two different empirically sharp deviations, then condition
    # them in the common covariance of the mode. The signs are not probabilities.
    sharp = np.clip(sharpness/max(1.e-5, np.median(sharpness)), .6, 1.3)
    order = np.argsort(norm/(sharp**2), kind='stable')
    i = int(order[0])
    subset = order[1:max(3, n//3)]
    j = subset[np.argmax(np.sum((observations[subset]-observations[i])**2, 1)*sharp[subset])]
    initial = np.full((2, n), .10/n)
    initial[0, i] += .90
    initial[1, j] += .90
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
            roi, delta = _patch(gray, points, bank['part'+str(part)][ids], part,
                                bank['lips'][ids] if oral else None)
            pieces.append((roi, delta))
            n, h, w = delta.shape
            region = tuple(slice(t.start//16, t.stop//16) for t in roi)
            residual[(slice(None),)+region] += delta.reshape(n, h//16, 16, w//16, 16).mean((2, 4))
        obs = residual[:, np.any(residual != 0., axis=0)]
        sharp = np.zeros(len(ids))
        for roi, delta in pieces:
            # High-band energy on the absolute draft, excluding unchanged pixels.
            ref = gray[roi]
            for idx, plane in enumerate(delta):
                q = plane+ref
                band = cv2.GaussianBlur(q, (0, 0), .75)-cv2.GaussianBlur(q, (0, 0), 2.)
                sharp[idx] += np.sqrt(np.mean(band[np.abs(plane) > .1]**2)) if np.any(np.abs(plane) > .1) else 0.
        final, seeds = _coefficients(obs, solver, 6., sharp)
        for j, weights in enumerate(final):
            edit = np.zeros_like(gray)
            for roi, delta in pieces:
                edit[roi] += np.einsum('i,ijk->jk', weights.astype('f'), delta)
            # Feather a small compensation for the second resampling.
            picture = gray+edit
            mask = cv2.GaussianBlur(np.minimum(np.abs(edit)/4., 1.), (0, 0), 1.6)
            edit += .26*mask*(picture-cv2.GaussianBlur(picture, (0, 0), 1.45))
            if oral and label in (2, 3):
                # Only brighten chroma toward neutral in the visible, bright
                # inner mouth. Projection restores the measured color sums.
                inside = _lip_masks([bank['lips'][ids[seeds[j].argmax()], 12:]],
                                    chart(points, 2), gray.shape)[0]
                bright = np.clip((edit-4.)/36., 0., 1.)
                neutral = (gray[..., None]-pic)*(inside*bright)[..., None]
                edit = edit[..., None]+neutral
            else:
                edit = edit[..., None]
            variants.append((edit, dict(mode=label, draw=j, count=len(ids),
                initial=float(np.linalg.norm(seeds[j]@obs)), final=float(np.linalg.norm(weights@obs)),
                peak=float(np.max(np.abs(weights))))))
    return variants

def apply(raw, anchor, change, gain):
    if (change.shape not in ((512, 512), (512, 512, 1), (512, 512, 3)) or not np.isfinite(change).all()
            or not 0 < gain <= 1.25):
        raise ValueError('Invalid luminance edit')
    if change.ndim == 2:
        change = change[..., None]
    draft = np.clip(np.rint(anchor+gain*change), 0., 255.).astype('u1')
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


def refine(raw, pictures, points, branch, infer, decode, register, *, limit=6):
    """Re-decode the new texture modes and measure again after registration.

    Keep the previous research baseline fixed. Compare the refined set with
    the direct surface set separately, so a duplicate cannot displace an old
    result or appear next to its own untreated counterpart.
    """
    n = branch['start']
    prior = branch['prior']
    selected = branch['ids'][len(prior):]
    if not 0 < n <= len(pictures) or len(points) != len(pictures):
        raise ValueError('Invalid surface collection')
    entries = list(selected)
    # One widest opening in addition to the visibly different shortlist.
    options = [i for i in range(n, len(pictures)) if branch['diagnostics'][i]['eligible']
               and 'mouth' in branch['steps'][i-n]]
    if options:
        widest = max(options, key=lambda i: branch['profiles'][i][4])
        if widest not in entries:
            entries.append(widest)
    anchor = pictures[branch['parent']]
    pics, pts = list(pictures[:n]), list(points[:n])
    steps = []
    y, x = np.mgrid[:512, :512]
    for source in entries:
        if not joint.CAMERA.contains(raw, pictures[source]):
            raise ValueError('Refinement requires a matching preimage')
        detail = decode(pictures[source])
        registered, _ = register(raw, detail)
        proposal = branch['steps'][source-n]
        alpha = np.zeros((512, 512), np.float32)
        for k in range(3):
            if ('mouth' if k == 2 else 'eyes') not in proposal:
                continue
            inv = cv2.invertAffineTransform(chart(points[branch['parent']], k))
            h, w = PARTS[k][:2]
            u = inv[0, 0]*x+inv[0, 1]*y+inv[0, 2]-(w-1)*.5
            v = inv[1, 0]*x+inv[1, 1]*y+inv[1, 2]-(h-1)*.5
            weight = np.clip((1.-np.hypot(u/(w*.53), v/(h*.48)))/.35, 0., 1.)
            alpha = np.maximum(alpha, weight)
        draft = np.rint(anchor+alpha[..., None]*(registered.astype(float)-anchor)).astype('u1')
        q = joint.project_face(raw, anchor, draft)
        if not joint.CAMERA.contains(raw, q):
            raise ArithmeticError('Refinement changed the input')
        try:
            mark = joint.locate(q, infer)
            joint.frame(mark)
            measure(q, mark)
        except ValueError:
            continue
        pics.append(q)
        pts.append(mark)
        steps.append(dict(source=source, proposal=proposal))
    states, info = graph(pics, pts)
    ids = choose(states, info, prior, n, limit)
    return pics, pts, dict(**info, ids=ids, prior=list(prior), start=n, steps=steps,
                           profiles=states.tolist(), parent=branch['parent'])
