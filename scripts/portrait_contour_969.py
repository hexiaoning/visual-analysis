"""Track eye and lip seams in one aligned crop and invert two exposure paths."""
import cv2
import numpy as np

from portrait_angular_953 import _midpoint
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def seam(cost):
    """Lowest-cost horizontal curve with a one-pixel slope bound."""
    if cost.ndim != 2 or not cost.size or not np.isfinite(cost).all():
        raise ValueError("Invalid seam costs")
    n, width = cost.shape
    parent = np.empty((width, n), np.int32)
    prev = cost[:, 0].astype(float)
    for j in range(1, width):
        p = np.pad(prev, 1, constant_values=np.inf)
        alternatives = np.stack([p[:-2]+.22, prev, p[2:]+.22])
        parent[j] = np.arange(n)+alternatives.argmin(0)-1
        prev = alternatives.min(0)+cost[:, j]
    path = np.empty(width, np.int32)
    path[-1] = prev.argmin()
    for j in range(width-1, 0, -1):
        path[j-1] = parent[j, path[j]]
    return path


def fields(source):
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype('f')
    dark = cv2.GaussianBlur(gray, (0, 0), 10.)-cv2.GaussianBlur(gray, (0, 0), 2.)
    if np.ptp(gray) == 0.:
        dark.fill(0.)
    opening, bend = np.zeros((2, 512, 512), 'f')
    curves = []
    for cx, cy, w, h in ((193, 240, 49, 22), (319, 240, 49, 22), (257, 371, 79, 31)):
        patch = dark[cy-h:cy+h+1, cx-w:cx+w+1]
        prior = (np.arange(-h, h+1)[:, None]/h)**2
        scale = max(5., float(patch.std()))
        path = seam(1.5*prior-patch/scale)
        line = cv2.GaussianBlur(path[None].astype('f'), (19, 1), 3.)[0]+cy-h
        curves.append(line.tolist())
        confidence = np.clip(patch[path, np.arange(len(path))].mean()/10., 0., 1.)
        u = np.arange(-w, w+1, dtype='f')[None]/w
        v = np.arange(512, dtype='f')[:, None]-line
        gate = (1.-u*u)**2*np.exp(-.5*(v/h)**2)*confidence
        sl = np.s_[:, cx-w:cx+w+1]
        opening[sl] += gate*(h*.24)*np.tanh(v/(h*.38))
        bend[sl] += gate*(h*.18)*(1.-6.*u*u)
    return opening, bend, curves


def replay_pair(center, grid, direction):
    """Correct the latent face against five samples along the local deformation."""
    maps = [grid+s*direction for s in (-1., -.5, .5, 1.)]

    def warp(pic, coords):
        return cv2.remap(pic, coords, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    def integrate(pic):
        return (pic+sum(warp(pic, m) for m in maps))*.2

    latent = center.copy()
    for _ in range(3):
        latent = np.clip(latent+.7*(center-integrate(latent)), 0., 255.)
    error = np.sqrt(np.mean((center[160:424, 112:400]-integrate(latent)[160:424, 112:400])**2))
    sharp = latent+.28*(latent-cv2.GaussianBlur(latent, (0, 0), 1.))
    return [np.rint(warp(sharp, maps[j])).clip(0, 255).astype(np.uint8) for j in (0, -1)], float(error)


def candidates(source):
    mid, _, error, grid, rot = _midpoint(source)
    center = np.rint(mid).clip(0, 255).astype(np.uint8)
    opening, bend, curves = fields(source)
    variants, local = [], []
    for field in (opening, bend):
        direction = rot.copy()
        direction[..., 1] += field
        pair, rms = replay_pair(mid, grid, direction)
        variants.extend(pair)
        local.append(rms)
    pics = np.stack([source, center, *variants])
    ids, sim, sharp = select(pics)
    return pics, dict(ids=ids, fit=sim.tolist(), edge=sharp, rms=error, paths=curves, local=local)

def screen_route(source):
    """Never bend a strong periodic screen pattern into an apparent expression."""
    from portrait_spectral_source import periodic

    raw = source.astype('f')
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    clean = periodic(gray)
    roi = np.s_[164:411, 128:384]
    energy = float(np.std((gray-clean)[roi]))
    high = float(np.std((gray-cv2.GaussianBlur(gray, (0, 0), 2.))[roi]))
    if energy < 3. or energy < .35*high:
        return source, energy, False
    out = np.stack([periodic(channel) for channel in cv2.split(raw)], axis=2)
    return np.rint(out).clip(0, 255).astype(np.uint8), energy, True


def guarded(source):
    clean, energy, detected = screen_route(source)
    if detected:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    pics, meta = candidates(source)
    return pics, dict(**meta, periodic=energy, guarded=False)


def coarse(pics):
    """Move only broad contours, preserving midpoint high frequencies."""
    center = pics[1].astype('f')
    base = center+.25*(center-cv2.GaussianBlur(center, (0, 0), 1.))
    out = [pics[0], pics[1]]
    for q in pics[2:]:
        delta = cv2.GaussianBlur(q.astype('f')-center, (0, 0), 2.5)
        out.append(np.rint(base+delta).clip(0, 255).astype(np.uint8))
    views = np.stack(out)
    return views, select(views)[0]


def select(pics):
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    sim = feat@feat[0]
    sharp = [float(edge_strength(q)) for q in pics]
    distinct = distinct_views(pics, pics[0])
    ids = [1]
    for j in range(2, len(pics)):
        if (sim[j] >= .55 and .90*sharp[1] <= sharp[j] <= 2.*sharp[1]
                and all(distinct(j, k) for k in ids)):
            ids.append(j)
    return ids, sim, sharp