"""Spatially restricted GFPGAN controls and factorized single-observation proposals."""
from itertools import product

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import locate, frame, measurements
from portrait_brow_profiles import _protect
from portrait_shape_atlas import _basis, _warp, SCALES


def regression(observations):
    """Return eight rows of ridge weights for streaming W+ and spatial maps."""
    data = np.asarray(observations, float)
    if (data.ndim != 2 or data.shape[1] != 12 or len(data) < 48
            or not np.isfinite(data).all() or np.any(data.std(0) < 1.e-5)):
        raise ValueError("Expected nonconstant measurements on 48 or more photos")
    norm = (data - data.mean(0)) / data.std(0)
    z = np.clip(norm, -2.5, 2.5)
    z -= z.mean(0)
    weights = np.linalg.solve(z.T @ z + .18*len(z)*np.eye(z.shape[1]), z.T)
    # Six shape measurements, horizontal gaze, and mouth brightness.
    return np.float32(weights[[0, 1, 2, 3, 4, 5, 6, 8]])


def controls():
    """Eight paired controls, with the center supplied by unmodified decoding."""
    for i, (a, b, c) in enumerate(product((-1., 1.), repeat=3)):
        nose = (-1., .4, .7, -.25, .25, -.7, -.4, 1.)[i]
        yield np.float32([a, b, nose, b*c, a*b, a*c, c, a*b*c])


def support(points):
    centers, u, v, scale = frame(points)
    y, x = np.indices((512, 512), dtype=np.float32)
    snout = .5*(points[54]+points[55:60].mean(0))
    lips = points[76:88].mean(0)
    first = round((centers[:, 1].max()+snout[1])/32)*16
    second = round((snout[1]+lips[1])/32)*16
    if not 160 <= first < first+32 <= second <= 416:
        raise ValueError("Cannot separate facial bands")

    def bump(at, w, h):
        dx, dy = (x-at[0])/scale, (y-at[1])/scale
        distance = np.hypot((dx*u[0]+dy*u[1])/w, (dx*v[0]+dy*v[1])/h)
        return smooth((1.15-distance)/.46)

    def smooth(s):
        t = np.clip(s, 0., 1.)
        return t*t*(3.-2.*t)
    eyes = np.maximum(*(bump(c-v*scale*16., 70., 67.) for c in centers))
    nose = bump(snout, 65., 45.)
    mouth = bump(lips, 101., 62.)
    upper = eyes*smooth((first-y-4)/13.)
    mid = nose*smooth((y-first-3)/11.)*smooth((second-y-4)/11.)
    lower = mouth*smooth((y-second-3)/13.)
    return (int(first), int(second)), np.float32([upper, mid, lower])


def steer(features, directions, control, masks):
    """Apply spatial latent changes only in their own anatomical region."""
    if (np.shape(control) != (8,) or not np.isfinite(control).all()
            or len(features) != 15 or len(directions) != 9):
        raise ValueError("Bad latent dimensions")
    weights = np.float32(np.float32(control)*[2.35, 1.75, 2.30, 1.60, 1.45, 1.35, 2.10, 1.15])
    edited = []
    for i, (x, basis) in enumerate(zip(features, directions)):
        if x.shape[0] != 1 or basis.shape != (8, *x.shape[1:]):
            raise ValueError("Bad regression coefficients")
        if i == 0:
            delta = (weights @ basis.reshape(8, -1)).reshape(x.shape)
            delta[:, :2] = 0.
            delta[:, 2:5] *= .25
            delta[:, 5:] *= .65
        else:
            side = x.shape[-1]
            delta = np.zeros_like(x)
            for mask, indices in zip(masks, ((0, 1, 6), (2,), (3, 4, 5, 7))):
                layer = cv2.resize(mask, (side, side), interpolation=cv2.INTER_AREA)
                field = sum(weights[j]*basis[j] for j in indices)
                delta += layer*field
            delta *= (.6, .85, 1., 1.)[(i-1)//2]
        edited.append(x+delta)
    return tuple(edited)+tuple(features[9:])


def sources(raw, guide, encode, decode, infer, directions):
    """Keep neutral seam strips fixed while projecting each parent independently."""
    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected one BGR8 32px observation")
    camera = BlockMeanCamera(16)
    features = encode(guide)
    neutral = decode(features).copy()
    anchor = camera.project_smooth(raw, neutral)
    try:
        p = locate(anchor, infer)
        seams, masks = support(p)
    except ValueError:
        return (256, 320), [(anchor, 0.)]
    state = measurements(p)
    field = _protect(p, _basis(p, state))
    region = masks.sum(axis=0)
    fixed = region == 0
    limits = [min(2.8, .28*max(0., state[0])), 5.5, 7., 9.,
              min(3., .25*max(0., state[4])), 5.5]
    rows = [(anchor, 0.)]
    for command in controls():
        edited = decode(steer(features, directions, command, masks))
        for factor in (1., .75, .5, .25):
            warped = _warp(edited, field, factor*command[:6]*limits)
            if warped is not None:
                break
        if warped is None:
            warped = edited
        draft = anchor + (warped.astype('f')-neutral)*region[:, :, None]
        draft = np.clip(np.rint(draft), 0, 255).astype('u1')
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        image = camera.project_smooth(raw, draft, preserve=fixed, feather=5.)
        if not camera.contains(raw, image) or not np.array_equal(image[fixed], anchor[fixed]):
            raise ArithmeticError("Inconsistent regional projection")
        rows.append((image, cost))
    return seams, rows


def compose(images, seams, code):
    if (len(seams) != 2 or any(y % 16 for y in seams) or not 0 < seams[0] < seams[1] < 512
            or len(code) != 3 or min(code) < 0 or max(code) >= len(images)):
        raise ValueError("Incompatible bands")
    a, b = seams
    i, j, k = code
    return np.concatenate((images[i][:a], images[j][a:b], images[k][b:]))


def grid(states):
    """Approximate shape by region. Re-measure the complete selected portraits."""
    states = np.asarray(states, float)
    if (states.ndim != 2 or states.shape[1] != 6 or not 1 <= len(states) <= 9
            or not np.isfinite(states).all()):
        raise ValueError("Expected up to nine six-dimensional shapes")
    codes = np.array(list(product(range(len(states)), repeat=3)), dtype=int)
    x, y, z = codes.T
    return codes, np.column_stack((states[x, :2], states[y, 2], states[z, 3:]))


def profile(pic, infer):
    from portrait_texture_alignment import descriptors

    return measurements(locate(pic, infer))/SCALES, descriptors(pic)[4].reshape(4, -1)


def rank(states, model, eligible, count):
    """Greedily reduce both typical distance and residual gaps in the calibrated tails."""
    from portrait_joint_views import support

    states = np.asarray(states, float)
    eligible = np.asarray(eligible, bool).copy()
    if (not 1 <= count <= 40 or states.ndim != 2 or states.shape[1] != 6 or not len(states)
            or eligible.shape != (len(states),) or not eligible[0]
            or not np.isfinite(states).all()):
        raise ValueError("Invalid proposal budget or eligibility")
    targets = support(states[0], model)
    center = targets[0]
    # Put equal weight on a denser core and the broader envelope.
    targets = np.concatenate([targets, center+.5*(targets-center)], axis=0)
    d = np.sqrt(np.mean((states[:, None]-targets[None])**2, axis=2))
    indices = []
    gap = d.max(0)
    for step in range(count):
        if not eligible.any():
            break
        if step:
            remaining = np.minimum(gap, d)
            loss = .62*remaining.mean(1)+.28*np.partition(remaining, -20, axis=1)[:, -20:].mean(1)
            loss += .10*remaining.max(1)
            j = int(np.argmin(np.where(eligible, loss, np.inf)))
        else:
            j = 0
        indices.append(j)
        gap = np.minimum(gap, d[j])
        eligible &= np.linalg.norm(states-states[j], axis=1) >= .25
    return indices


def distinct(a, b):
    motion = abs(a[0]-b[0])
    energy = np.sqrt(np.mean((a[1]-b[1])**2, axis=1))
    return ((max(motion[:2]) >= .80 and energy[:2].min() >= .012)
            or (motion[2] >= .8 and energy[2] >= .012)
            or (max(motion[3:]) >= .76 and energy[3] >= .012))


def shortlist(rows, seams, model, infer, *, search=16, budget=5):
    """Use low-cost proposals, then verify visibility on full images before selection."""
    if not 1 <= budget <= search <= 32:
        raise ValueError("Invalid budgets")
    images = [p for p, c in rows]
    parent = [profile(p, infer) for p in images]
    center = parent[0][1].std()
    valid = np.array([i == 0 or (0 <= cost <= 4.5 and
                      .75*center <= parent[i][1].std() <= 1.30*center)
                      for i, (_, cost) in enumerate(rows)])
    codes, estimated = grid([p[0] for p in parent])
    candidates = rank(estimated, model, valid[codes].all(1), search)
    diag = [i for i, (a, b, c) in enumerate(codes) if a == b == c]
    pool = list(dict.fromkeys(diag+candidates))
    measured = []
    for i in pool:
        if i in diag:
            measured.append(parent[diag.index(i)])
        else:
            full = compose(images, seams, codes[i])
            measured.append(profile(full, infer))
    geometry = np.array([p[0] for p in measured])
    levels = [float(p[1].std()) for p in measured]
    allowed = [all(valid[codes[i]]) and .75*center <= lev <= 1.30*center
               for i, lev in zip(pool, levels)]
    allowed[0] = True
    order = rank(geometry, model, allowed, len(pool))
    keep = []
    for j in order:
        if all(distinct(measured[j], measured[k]) for k in keep):
            keep.append(j)
            if len(keep) == budget:
                break
    return dict(codes=codes[pool].tolist(), shapes=geometry.tolist(), levels=levels,
                estimates=estimated[pool].tolist(), ids=keep, eligible=list(map(bool, allowed)),
                parents=len(diag), grid=len(codes), search=[pool.index(i) for i in candidates])


def predict(raw, detail, encode, decode, infer, directions, model, *, search=16, budget=5):
    """The only subject-specific input is the 32px observation."""
    from portrait_detail_branches import restore

    seams, rows = sources(raw, restore(raw, detail), encode, decode, infer, directions)
    if len(rows) == 1:
        return [((0, 0, 0), rows[0][0])]
    info = shortlist(rows, seams, model, infer, search=search, budget=budget)
    images = [q for q, cost in rows]
    return [(tuple(info['codes'][i]), compose(images, seams, info['codes'][i])) for i in info['ids']]
