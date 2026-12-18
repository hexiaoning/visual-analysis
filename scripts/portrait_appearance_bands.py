"""Sample line texture and binocular gaze from one aligned observation.

The offline model retains only signed skin bands, low resolution descriptors
and gaze statistics. A donor never supplies the underlying face or eye pixels.
"""
import cv2
import numpy as np

import portrait_aperture_regression as aperture
import portrait_shape_statistics as shape
from portrait_preimage import BlockMeanCamera
from portrait_phase_correction import project_face

LABELS = aperture.LABELS + ('lines-a', 'lines-b', 'gaze-', 'gaze+',
                            'lines-a-left', 'lines-b-right', 'open-lines', 'close-lines')


def _frame(points):
    eyes, u, v, scale = shape.frame(points)
    matrix = np.stack([u, v], axis=1)*scale
    return np.float32(np.column_stack([matrix, eyes.mean(0)-matrix@[128., 112.]]))


def _patch(gray, points):
    return cv2.warpAffine(np.float32(gray), _frame(points), (256, 272),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)


def _soft(x):
    z = np.clip(x, 0., 1.)
    return z*z*(3.-2.*z)


def _blur(x, width):
    return cv2.GaussianBlur(x, (0, 0), width)


def _areas():
    y, x = np.mgrid[-112:160, -128:128].astype('f')
    a = abs(x)
    forehead = _soft((-y-54)/19)*_soft((y+112)/17)*_soft((100-a)/19)
    outside = _soft((a-86)/15)*_soft((128-a)/11)*_soft((43-abs(y-16))/21)
    bags = _soft((y-13)/12)*_soft((51-y)/17)*_soft((50-abs(a-69))/21)
    cheek = _soft((y-44)/24)*_soft((125-y)/20)*_soft((40-abs(a-82))/22)
    return np.stack([forehead, np.maximum(outside, bags), cheek])


def _coarse(patch):
    sub = cv2.resize(patch, (16, 17), interpolation=cv2.INTER_AREA)
    windows = (sub[:10, 1:-1], sub[5:9, 1:-1], sub[6:15, 1:-1])
    return [(p-p.mean())/np.sqrt(p.var()+36.) for p in windows]


def _gaze(points):
    eyes, u, _, scale = shape.frame(points)
    return float((points[96:]-eyes).mean(0)@u/scale)


def build(luminance, points, indices):
    """Compile a small model from pairs in the training split only."""
    n = len(luminance)
    if (not isinstance(luminance, np.ndarray) or luminance.dtype != np.uint8
            or luminance.shape != (n, 512, 512) or n < 32
            or np.shape(points) != (n, 98, 2) or len(indices) < 6
            or len(set(indices)) != len(indices)
            or any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in indices)):
        raise ValueError('Invalid appearance training split')
    bands, descriptors, gaze = [], [], []
    for i, (image, landmarks) in enumerate(zip(luminance, points)):
        p = _patch(image, landmarks)
        descriptors.append(_coarse(p))
        gaze.append(_gaze(landmarks))
        if i in indices:
            # Remove broad shading, exclude high contrast edges, and limit
            # the amplitude of fine skin furrows. No DC component is retained.
            high = _blur(p, .6)-_blur(p, 4.2)
            strength = np.sqrt(_blur(high*high, 5.)+1.)
            signal = high*np.minimum(1.45, 9./strength)
            bands.append(22.*np.tanh(signal/22.)*_areas().max(0))
    return dict(bands=np.float32(bands), marked=np.array(sorted(indices)),
                gaze=np.array(gaze), **{'desc'+str(j): np.stack(v)
                                        for j, v in enumerate(zip(*descriptors))})


def _condition(patch, landmarks, model):
    distances = []
    for j, q in enumerate(_coarse(patch)):
        gap = model['desc'+str(j)]-q
        distances.append((gap**2).mean((1, 2)))
    subset = np.argsort(distances[1], kind='stable')[:32]
    # In highly oblique poses do not pull a pupil back toward the median.
    gaze = _gaze(landmarks)
    low, high = np.quantile(model['gaze'][subset], [.08, .92])
    shifts = np.clip([low-gaze, high-gaze], -6., 6.)
    masks = _areas()
    local = _blur(patch, 2.)
    contrast = np.sqrt(_blur((patch-local)**2, 3.)+.1)
    # Suppress transfer across hair, frames and other strong target edges.
    free = _soft((14.-contrast)/10.)*_soft((patch-8)/32.)*_soft((250.-patch)/28.)
    fields = np.zeros((2, *patch.shape), 'f')
    selected = []
    for j, region in enumerate(masks):
        d = distances[j][model['marked']]
        bands = model['bands']
        power = np.sqrt(np.sum(bands**2*region, axis=(1, 2))/region.sum())
        # Reward coherent visible lines but not large edges or shadows.
        cost = d+.28*np.log((power+.25)/5.)**2
        rank = np.argsort(cost, kind='stable')
        first = rank[0]
        others = rank[1:min(7, len(rank))]
        diff = np.mean(abs(bands[others]-bands[first])*region, axis=(1, 2))
        second = others[np.argmax(diff/(.2+cost[others]))]
        selected.append(model['marked'][[first, second]].tolist())
        for pos, k in enumerate((first, second)):
            fields[pos] += region*bands[k]*min(1.8, 6.8/max(.5, power[k]))
    return fields*free, shifts, selected


def _eyes(pic, landmarks, amount):
    """Translate a bounded iris core while respecting the eyelid and eye corners."""
    eyes, u, v, scale = shape.frame(landmarks)
    y, x = np.mgrid[:512, :512].astype('f')
    shift = np.zeros_like(y)
    for j, center in enumerate(eyes):
        loop = landmarks[60+8*j:68+8*j]
        width = np.ptp(loop@u)/scale
        height = np.ptp(loop@v)/scale
        pupil = landmarks[96+j]
        if width < 24. or height < 8. or np.linalg.norm(pupil-center)/scale > .3*width:
            continue
        a = (x-pupil[0])*u[0]+(y-pupil[1])*u[1]
        b = (x-center[0])*v[0]+(y-center[1])*v[1]
        extent = .5*width-abs((pupil-center)@u)/scale
        stretch = np.clip(amount, -.24*extent, .24*extent)
        shift += (scale*stretch*_soft((extent-abs(a)/scale)/(.69*extent))
                  *_soft((.55*height-abs(b)/scale)/(.35*height)))
    return cv2.remap(pic, np.float32(x-shift*u[0]), np.float32(y-shift*u[1]),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def variants(raw, parents, model, infer):
    """Two texture patterns, two gaze changes and four combinations."""
    if (np.shape(raw) != (32, 32, 3) or len(parents) != 5 or
            not all(BlockMeanCamera(16).contains(raw, p) for p in parents)):
        raise ValueError('Expected five aligned parents with identical RGB8 replay')
    anchor = parents[0]
    landmarks = shape.locate(anchor, infer)
    coarse = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), (512, 512),
                        interpolation=cv2.INTER_CUBIC)
    fields, shifts, selected = _condition(_patch(coarse, landmarks), landmarks, model)
    gray = _patch(cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY), landmarks)
    edge = np.sqrt(_blur((gray-_blur(gray, 2.))**2, 3.)+.1)
    fields *= _soft((15.-edge)/11.)
    changes = [cv2.warpAffine(f, _frame(landmarks), (512, 512)) for f in fields]
    def alter(base, texture=None, eye=None):
        image = parents[base] if eye is None else _eyes(parents[base], landmarks, shifts[eye])
        if texture is not None:
            image = np.clip(np.rint(image+changes[texture][..., None]), 0, 255).astype('u1')
        return project_face(raw, anchor, image)
    for args in ((0, 0, None), (0, 1, None), (0, None, 0), (0, None, 1),
                 (0, 0, 0), (0, 1, 1), (1, 0, None), (2, 1, None)):
        yield alter(*args), dict(config=args, shifts=shifts.tolist(), regions=selected)


def profile(pic, points, anchor):
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    p = _patch(gray, anchor)
    band = _blur(p, .65)-_blur(p, 4.2)
    areas = _areas()
    power = np.sqrt((areas*band**2).sum((1, 2))/areas.sum((1, 2)))
    eyes, u, _, scale = shape.frame(points)
    iris = (points[96:]-eyes)@u/scale
    # Offsets are measured in the same fixed frame across all proposals.
    return np.r_[power, iris], band


def evidence(first, second):
    signature, a = first
    other, b = second
    delta = signature-other
    areas = _areas()
    diff = np.sqrt(np.sum(areas*(a-b)**2, axis=(1, 2))/areas.sum((1, 2)))
    # For lines, require a material change of energy in addition to raw pixel
    # differences. A small spatial shift of the same lines should not qualify.
    lines = abs(delta[0]) >= 2. and diff[0] >= 4. and (
        (abs(delta[1]) >= 1. and diff[1] >= 3.) or
        (abs(delta[2]) >= 1. and diff[2] >= 3.))
    eyes = [np.mean((a[99:125, x-23:x+23]-b[99:125, x-23:x+23])**2)**.5
            for x in (64, 192)]
    gaze = min(eyes) >= 7. and (min(delta[3:]) >= 1.8 or max(delta[3:]) <= -1.8)
    return 'lines' if lines else 'gaze' if gaze else None


def select(pics, infer):
    from portrait_appearance_separation import choose, representatives
    from portrait_preserve_candidates import expand

    if len(pics) != len(LABELS):
        raise ValueError('Expected five decodes and eight appearance hypotheses')
    graph = choose(pics, infer)
    graph.update(old=graph['core'], flexible=graph['ids'])
    graph['unmodified'] = expand(graph, original_count=5)
    points = [shape.locate(p, infer) for p in pics]
    profiles = [profile(p, q, points[0]) for p, q in zip(pics, points)]
    adj, dist = graph['edges'], graph['distances']
    added = []
    for j in range(5, len(pics)):
        for i in range(j):
            tag = evidence(profiles[i], profiles[j])
            if tag and not adj[i][j]:
                adj[i][j] = adj[j][i] = True
                added.append([i, j, tag])
            delta = profiles[i][0]-profiles[j][0]
            d = np.sqrt(np.mean((delta/[5., 5., 5., 4., 4.])**2))
            dist[i][j] = dist[j][i] = float(np.hypot(dist[i][j], .5*d))
    graph['profiles'] = [p.tolist() for p, _ in profiles]
    graph['added'] = added
    valid = [q['eligible'] for q in graph['diagnostics']]
    graph['equal'] = representatives(valid, dist, adj, len(graph['core']), exact=True)
    graph['ids'] = expand(graph, original_count=5)
    return graph


def predict(raw, bank, upsample, decode, model, infer):
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents + [q for q, _ in variants(raw, parents, model, infer)]
    return [(LABELS[i], pics[i]) for i in select(pics, infer)['ids']]
