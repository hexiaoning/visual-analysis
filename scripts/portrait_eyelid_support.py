"""Blink and open-eye proposals for a single area observation.

Estimate the upper lash curve on the generated face. Closing removes the
interior of each eye. Opening uses a pooled, contrast-normalized training
template. Never fetch a donor or choose a state from the sharp target.
"""
import cv2
import numpy as np

from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

NAMES = ('blink', 'open', 'mirror-blink', 'mirror-open')


class UnsupportedGeometry(ValueError):
    """The eye corners or lid ordering do not support this edit."""


def _axes(eye):
    p = np.asarray(eye, np.float32)
    if p.shape != (8, 2) or not np.isfinite(p).all():
        raise ValueError('Expected eight finite eyelid landmarks')
    axis = p[4]-p[0]
    length = np.linalg.norm(axis)
    if not 20. <= length <= 100. or axis[0] < .65*length:
        raise UnsupportedGeometry('Unsupported eye geometry')
    u = axis/length
    return .5*(p[0]+p[4]), u, np.float32([-u[1], u[0]]), length/64.


def _gray(pic):
    if not isinstance(pic, np.ndarray) or pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('Expected a 512px BGR8 image')
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def train_open(samples):
    """Pool eyes across portraits in a coordinate frame based on the corners."""
    y, x = np.indices((81, 97), dtype='f')
    averages = []
    for pic, eyes in samples:
        if np.shape(eyes) != (16, 2):
            raise ValueError('Missing eyelid landmarks')
        gray = _gray(pic)
        pair = []
        for i in (0, 8):
            c, u, v, scale = _axes(eyes[i:i+8])
            xy = c+scale*((x[..., None]-48)*u+(y[..., None]-40)*v)
            patch = cv2.remap(gray, xy, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            if i:
                patch = cv2.flip(patch, 1)
            high = patch-_blur(patch, 11.)
            pair.append(high/max(float(high[20:60, 16:80].std()), 8.))
        averages.append(.5*(pair[0]+pair[1]))
    if len(averages) < 12:
        raise ValueError('Insufficient training portraits')
    # Trim the tails to limit eyeglass rims and stray hairs in the template.
    trim = len(averages)//8
    mean = np.sort(np.stack(averages), axis=0)[trim:-trim].mean(0)
    bands = mean+1.7*(mean-_blur(mean, 1.9))+.7*(mean-_blur(mean, 4.))
    rms = bands[20:60, 16:80].std()
    if not rms > .01:
        raise ValueError('No consistent structure')
    return np.clip(bands/rms, -3., 3.).astype('f')


def _bounds(points, center, u, v, scale, x):
    q = (np.asarray(points)-center)/scale
    def profile(indices):
        p = q[indices]
        xs = p@u
        if (np.diff(xs) < .1).any():
            raise UnsupportedGeometry('Crossed eyelid landmarks')
        return np.interp(x, xs, p@v).astype('f')
    top = profile([0, 1, 2, 3, 4])
    bottom = profile([0, 7, 6, 5, 4])
    return top, np.maximum(top, bottom)


def _edit(gray, points, template, mode, flip):
    center, u, v, scale = _axes(points)
    y, x = np.indices(gray.shape, dtype='f')
    a = ((x-center[0])*u[0]+(y-center[1])*u[1])/scale
    b = ((x-center[0])*v[0]+(y-center[1])*v[1])/scale
    top, bottom = _bounds(points, center, u, v, scale, a)
    width = np.clip((36.-np.abs(a))/8., 0., 1.)
    if mode == 'blink':
        # The lower rim moves less than the upper rim. On each side of
        # the seam pull skin from outside the interpalpebral opening.
        arch = np.maximum(0., 1.-(a/32.)**2)
        seam = .18*top+.82*bottom+1.7*arch
        dy = b-seam
        offset = np.where(dy < 0, top-seam-1., bottom-seam+1.)
        delta = scale*offset*np.clip(1.-np.abs(dy)/27., 0., 1.)**2
        skin = cv2.remap(gray, x+delta*v[0], y+delta*v[1], cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101)
        # Follow the darker of the existing upper lash and its near neighbors.
        line = np.minimum.reduce([cv2.remap(gray, x+scale*(top-b+k)*v[0],
                                  y+scale*(top-b+k)*v[1], cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101) for k in (-2., 0., 2.)])
        ink = np.exp(-.5*(dy/1.7)**2)
        closed = skin+ink*(np.minimum(line, skin-20.)-skin)
        return width*(closed-gray)
    if mode != 'open':
        raise ValueError('Unknown eyelid state')
    patch = cv2.remap(template, 48.+(-a if flip else a), 40.+b, cv2.INTER_CUBIC)
    base = _blur(gray, 10.*scale)
    inside = (abs(a)<32.) & (abs(b)<20.)
    if not inside.any():
        raise UnsupportedGeometry('Eye outside frame')
    contrast = np.clip((gray-base)[inside].std()*1.12, 18., 48.)
    mask = width*np.clip((25.-np.abs(b))/10., 0., 1.)
    return mask*(base+contrast*patch-gray)


def variants(raw, parent, points, template):
    gray = _gray(parent)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not BlockMeanCamera(16).contains(raw, parent)
            or np.shape(points) != (98, 2) or not np.isfinite(points).all()
            or not isinstance(template, np.ndarray) or template.shape != (81, 97)
            or template.dtype != np.float32 or not np.isfinite(template).all()
            or np.abs(template).max() > 3.):
        raise ValueError('Invalid observation, template or landmarks')
    for mode in ('blink', 'open'):
        change = sum(_edit(gray, points[i:i+8], template, mode, i == 68) for i in (60, 68))
        draft = np.clip(np.rint(parent.astype('f')+change[..., None]), 0, 255).astype('u1')
        yield project_face(raw, parent, draft)


def closure(raw, parent, points):
    """Remove visible iris and glints in all channels using the adjacent lid skin."""
    _gray(parent)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not BlockMeanCamera(16).contains(raw, parent)
            or np.shape(points) != (98, 2) or not np.isfinite(points).all()):
        raise ValueError('Inconsistent camera or eyelid data')
    return project_face(raw, parent, closed_draft(parent, points))


def closed_draft(parent, points):
    """Construct a blink hypothesis before applying the observation model."""
    _gray(parent)
    if np.shape(points) != (98, 2) or not np.isfinite(points).all():
        raise ValueError('Expected 98 finite WFLW points')
    out = parent.astype('f')
    for i in (60, 68):
        eye = np.float32(points[i:i+8])
        center, u, v, scale = _axes(eye)
        x0, y0 = np.floor(center).astype(int)-76
        if min(x0, y0) < 0 or max(x0, y0)+152 > 512:
            raise UnsupportedGeometry('Eye outside working area')
        y, x = np.indices((152, 152), dtype='f')
        x += x0
        y += y0
        a = ((x-center[0])*u[0]+(y-center[1])*u[1])/scale
        b = ((x-center[0])*v[0]+(y-center[1])*v[1])/scale
        top, bottom = _bounds(eye, center, u, v, scale, a)
        span = np.clip(1.-(a/32.)**2, 0., 1.)
        seam = .2*top+.8*bottom+1.6*span
        d = b-seam
        mask = np.clip((36.-np.abs(a))/7., 0., 1.)
        def sample(row):
            delta = (row-b)*scale
            return cv2.remap(parent, x+delta*v[0], y+delta*v[1],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype('f')
        # Monotone on both half-planes. Source coordinates never enter
        # the aperture, even far from the lash line on a wide-open eye.
        low = np.minimum(seam-1., top-3.)
        high = np.maximum(seam+1., bottom+3.)
        moved = np.where(d < 0., low+.6*d, high+.6*d)
        skin = sample(np.where(d < 0., np.minimum(b, moved), np.maximum(b, moved)))
        ridge = np.minimum.reduce([sample(top+s) for s in (-2., 0., 2.)])
        ridge = np.minimum(ridge, skin-32.)
        ink = np.exp(-.5*(d/1.6)**2)[..., None]
        closed = (1.-ink)*skin+ink*ridge
        roi = out[y0:y0+152, x0:x0+152]
        w = (mask*np.clip((34.-abs(d))/9., 0., 1.))[..., None]
        roi += w*(closed-roi)
    return np.clip(np.rint(out), 0, 255).astype('u1')


def eye_gaps(points):
    from portrait_shape_statistics import frame
    _, _, v, scale = frame(points)
    h = np.asarray(points)@v/scale
    return np.array([(h[i+5:i+8]-h[i+1:i+4]).mean() for i in (60, 68)])


def retain_blink(record, marks, baseline):
    """Keep the first pass intact. Require both eyes to change coherently."""
    options = []
    for i in (27, 28, 29, 30):
        if (not record['diagnostics'][i]['eligible']
                or any(not record['edges'][i][j] for j in baseline)):
            continue
        before = eye_gaps(marks[3+(i-27)//2])
        after = eye_gaps(marks[i])
        if (max(before) <= 15. and max(after) <= 7. and min(before-after) >= 1.25
                and abs(after[0]-after[1]) <= 4.):
            options.append((max(after), abs(after[0]-after[1]), i))
    return list(baseline)+([min(options)[2]] if options else [])


def expand(raw, drafts, points, template, infer, cover):
    from itertools import combinations
    from portrait_shape_statistics import locate
    from portrait_expression_sampler import graph
    from portrait_appearance_radius import pairwise
    from portrait_texture_alignment import descriptors

    if len(drafts) != 27 or np.shape(points) != (27, 98, 2):
        raise ValueError('Expected 27 first-stage proposals')
    pics = list(drafts)
    marks = list(np.float32(points))
    skipped = []
    for j in (3, 4):
        try:
            if template is None:
                src = drafts[j]
                gray = _gray(src)
                shift = sum(_edit(gray, marks[j][i:i+8], None, 'blink', i == 68) for i in (60, 68))
                draft = np.clip(np.rint(src.astype('f')+shift[..., None]), 0, 255).astype('u1')
                out = [project_face(raw, src, draft), closure(raw, src, marks[j])]
            else:
                out = list(variants(raw, drafts[j], marks[j], template))
        except UnsupportedGeometry:
            # Preserve indexing without admitting a repeated or invalid alternate.
            out = [drafts[j], drafts[j]]
            skipped.extend((len(pics), len(pics)+1))
        pics.extend(out)
        marks.extend(locate(p, infer) for p in out)
    states, record = graph(pics, marks)
    for j in skipped:
        record['diagnostics'][j]['eligible'] = False
    distances = pairwise(states, np.stack([descriptors(p) for p in pics]))
    edges = np.asarray(record['edges'])
    baseline = cover.select(dict(edges=edges[:27, :27].tolist(),
                                 diagnostics=record['diagnostics'][:27]),
                            distances[:27, :27])['ids']
    joint = cover.select(record, distances)['ids']
    good = np.asarray([row['eligible'] for row in record['diagnostics']])
    available = [i for i in range(27, 31) if good[i] and edges[i, baseline].all()]

    def rank(extra):
        gap = distances[good][:, baseline+list(extra)].min(1)
        return -len(extra), gap.max(), gap.mean(), extra

    extension = min((ids for n in range(len(available)+1) for ids in combinations(available, n)
                     if all(edges[i, j] for i, j in combinations(ids, 2))), key=rank)
    groups = dict(baseline=baseline, extended=baseline+list(extension), joint=joint)
    if template is None:
        groups['blink'] = retain_blink(record, marks, baseline)
    return pics, dict(**record, groups=groups, skipped=skipped, points=np.asarray(marks).tolist(),
                      states=states.tolist(), dist=distances.tolist())


def first_pass(raw, upsample, decode, fit, infer, cover):
    """Generate from one aligned 32px image and fixed, offline model parameters."""
    from portrait_cell_fit import proposals, NAMES as primary
    from portrait_branch_feedback import rerender
    from portrait_lid_modes import alternatives
    from portrait_shape_statistics import locate

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('Expected one 32px BGR8 image')
    drafts, info, _ = proposals(raw, upsample, decode, fit, infer)
    pics = list(drafts)
    for j in (3, 4):
        pics.extend(alternatives(raw, drafts[j], info['points'][j]))
    pics.extend(rerender(raw, drafts, decode, fit))
    marks = list(np.float32(info['points']))+[locate(p, infer) for p in pics[7:]]
    pics, record = expand(raw, pics, marks, None, infer, cover)
    names = list(primary)+[f'{s}-{i+1}' for s in ('motion', 'mirror-motion') for i in range(8)]
    names.extend(('feedback-a', 'feedback-a-fit', 'feedback-b', 'feedback-b-fit',
                  'blink', 'skin-blink', 'mirror-blink', 'mirror-skin-blink'))
    return pics, names, record


def predict(raw, upsample, decode, fit, infer, cover, *, policy='blink'):
    if policy not in ('baseline', 'blink'):
        raise ValueError('Invalid selection policy')
    pics, names, record = first_pass(raw, upsample, decode, fit, infer, cover)
    ids = record['groups'][policy]
    return [(names[i], pics[i]) for i in ids], dict(**record, ids=ids)
