"""Paired band-limited Riesz alternatives around a single-input ranked estimate."""
import cv2
import numpy as np

from portrait_select_970 import candidates as ranked
from portrait_angular_953 import estimate_motion
from portrait_branches import measured_features
from portrait_retain_anchor import distinct_views
from portrait_guided_phase import edge_strength


def riesz(image):
    """Return two odd quadratures. Reflection padding limits border wrap."""
    if image.ndim != 2 or min(image.shape) < 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite image plane")
    p = np.pad(image.astype('f'), 32, mode='reflect')
    h, w = p.shape
    y, x = np.ogrid[:h, :w]
    x, y = np.fft.fftfreq(w)[x], np.fft.fftfreq(h)[y]
    radius = np.maximum(1.e-8, np.hypot(x, y))
    spectrum = cv2.dft(p, flags=cv2.DFT_COMPLEX_OUTPUT)
    odd = np.stack([spectrum[..., 1], -spectrum[..., 0]], 2)
    def project(axis):
        k = np.where(axis == -.5, 0., axis/radius).astype('f')
        return cv2.idft(odd*k[..., None], flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)[32:-32, 32:-32]
    return np.stack([project(x), project(y)], axis=2)


def directions(source, anchor, proposals):
    def smooth(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    def gray(q):
        return cv2.cvtColor(q, cv2.COLOR_BGR2GRAY).astype('f')

    y = gray(anchor)
    carrier = smooth(y, 1.5)-smooth(y, 9.)
    quad = riesz(carrier)
    # Align local quadrature signs with the largest between-branch contrast.
    diff = np.stack([gray(q)-y for q in proposals])
    diff = np.stack([smooth(q, 1.5)-smooth(q, 9.) for q in diff])
    z = diff[:, 164:412, 116:396].reshape(len(diff), -1)
    coeff = np.linalg.eigh(z@z.T)[1][:, -1]
    guide = np.einsum('i,ijk->jk', coeff, diff)
    vec = smooth(quad*guide[..., None], 11.)
    energy = smooth((quad**2).sum(2), 11.)
    field = vec/np.sqrt((vec**2).sum(2)+(.06*energy+.1)**2)[..., None]
    # The second direction follows changes in motion across the exposure.
    _, _, rot, zoom = estimate_motion(source)
    v, u = np.mgrid[:512, :512].astype('f')
    u, v = (u-256.)/128., (v-288.)/128.
    path = np.stack([zoom*u-rot*v, zoom*v+rot*u], 2).astype('f')
    path /= np.sqrt((path**2).sum(2)+.12)[..., None]
    return np.stack([(quad*f).sum(2) for f in (field, path)])


def pair(anchor, response):
    """Opposite signed changes remain symmetric even at the byte boundaries."""
    if response.shape != anchor.shape[:2] or not np.isfinite(response).all():
        raise ValueError("Bad phase field")
    limit = np.minimum(anchor, 255-anchor).min(2).astype('f')
    delta = np.clip(np.rint(38.*np.tanh(response/38.)), -limit, limit)[..., None]
    return np.stack([anchor-delta, anchor+delta]).astype(np.uint8)


def candidates(source, model, params, beta):
    bank, row = ranked(source, model, params, beta)
    if row['guarded']:
        return bank, row
    first = row['ids'][0]
    anchor = bank[first]
    a, b = directions(source, anchor, bank[1:])
    pics = np.stack([source, anchor, *pair(anchor, .82*a), *pair(anchor, .82*b)])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    sim = feat@feat[0]
    sharp = [float(edge_strength(q)) for q in pics]
    distinct = distinct_views(pics, source)
    ids = [1]
    for j in (2, 3, 4, 5):
        if (sim[j] >= .55 and .90*sharp[1] <= sharp[j] <= 2.*sharp[1]
                and all(distinct(j, k) for k in ids)):
            ids.append(j)
    return pics, dict(ids=ids, first=first, fit=sim.tolist(), edge=sharp,
                      guarded=False, rms=row['rms'])