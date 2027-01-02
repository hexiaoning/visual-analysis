"""Exact block-camera alternatives and inner-feature separation."""
import cv2
import numpy as np

from portrait_feature_fidelity_1051 import camera_for
from portrait_sensor_consistency_1133 import learned, gray, byte, smooth
from portrait_exposure_replay_1038 import screen, choose
from portrait_shape_veto_1043 import layout, distance


def inner(pic):
    """Contrast-normalized signed edges in the eye and mouth regions."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected 512px BGR8')
    y = gray(pic)
    out = []
    for u, v in ((193, 233), (319, 233), (256, 370)):
        patch = y[v-36:v+36, u-56:u+56]
        bands = []
        for sigma in (2., 3.5):
            blurred = smooth(patch, sigma)
            a = np.stack([cv2.Sobel(blurred, -1, i, 1-i, scale=.125)
                          for i in (0, 1)], -1)
            bands.append(cv2.resize(a, (56, 36), interpolation=cv2.INTER_AREA))
        out.append(bands)
    return np.array(out)


def separation(a, b):
    if a.shape != (3, 2, 36, 56, 2) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError('invalid local edges')
    # Allow a two-pixel displacement separately in each region.
    def norm(x):
        return x/np.sqrt((x*x).sum((2, 3, 4), keepdims=True)+25.)
    def directed(p, q):
        center = norm(p[:, :, 2:34, 2:54])
        errors = []
        for y in range(1, 4):
            for x in range(1, 4):
                z = norm(q[:, :, y:y+32, x:x+52])
                errors.append(np.sqrt(((center-z)**2).sum((2, 3, 4))))
        return np.min(errors, axis=(0, 2))
    return float(np.median(np.minimum(directed(a, b), directed(b, a))))


def alternatives(obs, prior, weights):
    """Estimate common luminance, then vary source-supported residuals."""
    cam = camera_for(obs)
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError('bad guide')
    y = learned(gray(obs), weights)
    p = gray(prior)
    v, u = np.indices(y.shape, dtype='f')
    mask = np.exp(-.5*((u-256)/124.)**4)*(
        np.exp(-.5*((v-232)/42.)**4)+np.exp(-.5*((v-370)/36.)**4))
    # Derive an alternate pattern from the opposite side of this same face.
    residual = p-smooth(p, cam.scale*.55)
    reflected = cv2.flip(residual, 1)
    local = np.sqrt(smooth(residual**2, 10.)+16.)
    reflected *= np.clip(local/np.sqrt(smooth(reflected**2, 10.)+16.), .5, 1.6)
    common = .65*y+.35*p
    edge = y-smooth(y, 1.45)
    anchor = common+1.1*edge
    views = [p, anchor, anchor+.75*mask*(reflected-residual),
             anchor+mask*(reflected-.3*residual)]
    return np.stack([cam.project_smooth(obs, byte(prior.astype('f')+(q-p)[..., None]))
                     for q in views])


def qualify(obs, bank, calibration, detect, cutoff):
    cam = camera_for(obs)
    if not all(cam.contains(obs, q) for q in bank):
        raise ValueError('inconsistent replay')
    if not .0 < cutoff < 2.:
        raise ValueError('invalid cutoff')
    raw = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC)
    report = screen(raw, bank, calibration, detect)
    coarse = [layout(q) for q in bank]
    fine = [inner(q) for q in bank]
    old, links, scores = [], [], []
    for i, j in report['links']:
        d = distance(coarse[i], coarse[j])
        s = separation(fine[i], fine[j])
        scores.append([i, j, d, s])
        if d > .16:
            old.append((i, j))
        if d > .16 or s > cutoff:
            links.append((i, j))
    values = [r['eye']+r['train'] if r['clear'] and r['detector'] >= .32
              and min(r['eye'], r['train']) >= .55 else None for r in report['rows']]
    report.update(scores=scores, before=choose(values, old), links=links,
                  ids=choose(values, links))
    return report


def mouth_probes(obs):
    """Condition the prior on an open or closed mouth before exact projection."""
    camera_for(obs)
    raw = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC)
    y = gray(raw)
    row = smooth(y, 4.)[345:392, 223:289].mean(1)
    center = int(np.argmin(row))+345
    v, u = np.indices(y.shape, dtype='f')
    x = (u-256.)/63.
    h = v-center+10.*x*x
    mask = np.exp(-.5*x**6)
    skin = smooth(raw.astype('f'), 17.)
    seam = np.exp(-.5*(h/3.)**2)
    closed = skin*np.float32([.79, .71, .93])*(1.-.56*seam[..., None])
    inside = np.exp(-.5*((h-4.)/10.)**4)
    teeth = np.exp(-.5*((h-1.)/6.)**4)*np.exp(-.5*(x/.87)**6)
    opened = skin*.28+(175.*teeth)[..., None]
    result = []
    for edit, weight in ((closed, np.exp(-.5*(h/16.)**4)), (opened, inside)):
        a = .92*(mask*weight)[..., None]
        result.append(byte((1.-a)*raw+a*edit))
    return result


def expressions(obs, prior, weights, render):
    """Return replay-consistent proposals. Screening is a separate step."""
    cam = camera_for(obs)
    q = learned(gray(obs), weights)
    # Suppress seams between independently predicted cells.
    q = smooth(q, 1.15)
    out = [cam.project_smooth(obs, prior)]
    for proposal in [prior, *[render(a) for a in mouth_probes(obs)]]:
        p = gray(proposal)
        delta = smooth(q-p, 1.35)-smooth(q-p, 16.)
        edge = q-smooth(q, 1.9)
        guide = byte(proposal.astype('f')+(.35*delta+.75*edge)[..., None])
        out.append(cam.project_smooth(obs, guide))
    return np.stack(out)