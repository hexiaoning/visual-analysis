"""Fit conditional texture to a decoded face and reject inconsistent local motion."""
import cv2
import numpy as np

import portrait_balanced_frontier as previous
from portrait_phase_dictionary import CAMERA, REGIONS, _band, _ramp


def _smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)


def _align(source, texture):
    """Bidirectional subpixel matching on bandpass energy at two scales."""
    a = _band(source, 5.5)
    b = texture.astype('f')
    if b.shape != a.shape or not np.isfinite(b).all():
        raise ValueError('Invalid texture field')

    def guide(f):
        g = _smooth(f, 1.3)
        z = g/np.sqrt(16.+_smooth(g*g, 7.))
        return np.float32(np.clip(128.+48.*z, 0., 255.))

    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, .5, 3, 17, 4, 5, 1.2, 0)

    x, y = guide(a), guide(b)
    step = _smooth(flow(x, y), 2.7)
    height, width = a.shape
    xy = np.indices((height, width), dtype='f')[::-1].transpose(1, 2, 0)
    pos = xy+step
    reverse = cv2.remap(flow(y, x), pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    cycle = np.sum((step+reverse)**2, axis=2)
    aligned = cv2.remap(b, pos, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
    dx = np.gradient(step, axis=1)
    dy = np.gradient(step, axis=0)
    det = (1.+dx[:, :, 0])*(1.+dy[:, :, 1])-dx[:, :, 1]*dy[:, :, 0]
    inside = (pos[:, :, 0] >= 1.) & (pos[:, :, 0] < width-2.)
    inside &= (pos[:, :, 1] >= 1.) & (pos[:, :, 1] < height-2.)
    # Conflicting edges and highlights in dark regions should not introduce
    # an extra eyelid. Use local agreement, not brightness alone.
    stable = inside & (det > .45) & (det < 2.2) & (np.sum(step**2, 2) < 100.)
    energy = _smooth(a*a, 4.)
    other = _smooth(aligned*aligned, 4.)
    corr = _smooth(a*aligned, 4.)/np.sqrt((energy+2.)*(other+2.))
    confidence = np.clip((corr-.05)/.65, 0., 1.)*np.exp(-cycle/10.)
    confidence *= np.clip((_smooth(source, 5.)-8.)/40., 0., 1.)
    confidence *= np.clip((246.-_smooth(source, 5.))/26., 0., 1.)
    gain = np.clip(np.sqrt((energy+4.)/(other+4.)), .48, 1.65)
    field = aligned*gain
    w = _smooth(confidence*stable, 1.6)*stable
    # Preserve the edge amplitude during a blend; reduce the width of
    # the highest-frequency transitions to retain fine line structure.
    mix = .65*w
    blend = a+(field-a)*mix
    scale = np.sqrt((energy+4.)/(_smooth(blend*blend, 4.)+4.))
    blend *= np.clip(scale, .9, 1.23)
    change = blend-a+.14*w*_band(field, 1.35)
    limit = np.minimum(38., .98*np.sqrt(energy)+3.)
    return np.clip(change, -limit, limit)*stable, float(w.mean())


def render(raw, base, fields, modes):
    if (np.shape(raw) != (32, 32, 3) or not CAMERA.contains(raw, base)
            or len(fields) != len(REGIONS) or len(modes) != len(REGIONS)):
        raise ValueError('Bad observation, anchor or number of regions')
    out = base.copy()
    support = []
    for region, (l, r, t, b) in enumerate(REGIONS):
        center, residual, _ = fields[region]
        j = modes[region]
        if type(j) is not int or not -1 <= j < len(residual):
            raise ValueError('Unavailable detail mode')
        target = center if j < 0 else center+residual[j]
        box = np.s_[16*t:16*b, 16*l:16*r]
        src = base[box]
        delta, w = _align(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype('f'), target)
        support.append(w)
        window = _ramp(*delta.shape)
        draft = np.rint(src.astype('f')+(window*delta)[..., None]).clip(0, 255).astype('u1')
        out[box] = CAMERA.project_smooth(raw[t:b, l:r], draft, preserve=window == 0., feather=6.)
    return out, support


def variants(raw, images, record, prior):
    if (len(images) != len(record['states']) or np.shape(raw) != (32, 32, 3)
            or not all(CAMERA.contains(raw, p) for p in images)):
        raise ValueError('Expected images from one registered observation')
    central = record['chosen']['ids']
    boundary = previous.minimax(record['states'], record)['ids']
    sequence = []
    for j in range(max(len(central), len(boundary))):
        for group in (central, boundary):
            if j < len(group) and group[j] not in sequence:
                sequence.append(group[j])
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    fields = [prior.fields(gray, j) for j in range(2)]
    for i in range(12):
        k = sequence[i % len(sequence)]
        modes = [-1, -1] if i < 4 else [i-4, (3*(i-4)) % 8]
        pic, support = render(raw, images[k], fields, modes)
        yield pic, dict(parent=k, modes=modes, support=support,
                        sources=[None if j < 0 else q[2][j] for j, q in zip(modes, fields)])
