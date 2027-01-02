"""Appearance hypotheses projected to the same integer strip observation."""
import cv2
import numpy as np

from portrait_strip_camera_1119 import project


def render(obs, estimate):
    if (obs.shape != (128, 32, 3) or obs.dtype != np.uint8 or
            estimate.shape != (512, 512) or not np.isfinite(estimate).all()):
        raise ValueError('invalid observation or prediction')
    color = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC).astype('f')
    base = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    y, x = np.indices(base.shape, dtype='f')
    # Perturb horizontal position across the midline and within each eye socket.
    upper = np.exp(-.5*(((y-235.)/40.)**4+((x-256.)/114.)**4))
    lower = np.exp(-.5*(((y-364.)/38.)**4+((x-256.)/82.)**4))
    fields = [np.tanh((x-256.)/26.)*(upper-lower),
              np.tanh((x-256.-62.*np.tanh((x-256.)/18.))/21.)*upper
              + np.tanh((x-256.)/36.)*lower]
    delta = estimate.astype('f')-base
    low = cv2.GaussianBlur(delta, (0, 0), 1.5)
    centers = [base+low+gain*(delta-low) for gain in (1., 1.75)]
    def encode(q):
        return project(obs, color+(q-base)[..., None])
    out = list(map(encode, centers))
    for field in fields:
        for q in centers:
            for sign in (-1., 1.):
                p = cv2.remap(q, x+sign*6.*field, y, cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT101)
                out.append(encode(p))
    return np.stack(out)

def guided(obs, estimate, prior):
    """Restore continuous edges while bounding detail foreign to the strip prediction."""
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError('invalid prior')
    center = render(obs, estimate)[0]
    def gray(a):
        return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype('f')
    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)
    a, b = gray(center), gray(prior)
    u, v = a-blur(a, 5.), b-blur(b, 5.)
    def avg(q):
        return cv2.boxFilter(q, -1, (25, 25))
    corr = (avg(u*v)+1.)/np.sqrt((avg(u*u)+1.)*(avg(v*v)+1.))
    # At uncertain contours keep more of the measured vertical transitions.
    w = .3+.52*np.clip(corr, 0., 1.)
    shared = blur(a, 5.)+u*(1.-w)+v*w
    texture = a-blur(a, 1.)
    detail = cv2.GaussianBlur(texture, (1, 5), 0., sigmaY=.72)
    out = render(obs, shared+.66*detail)
    out[1] = project(obs, prior)
    return out


def balanced(report, minimum):
    """Prefer a complete opposite pair before unrelated high-scoring endpoints."""
    scores, quality = report['scores'], report['coherence']
    if (len(scores) != 10 or len(quality) != 10 or not np.isfinite(quality).all()
            or not np.isfinite(minimum) or minimum < 0
            or any(v is not None and not np.isfinite(v) for v in scores)):
        raise ValueError('invalid evidence')
    edges = {tuple(p) for p in report['directional']}
    def valid(j):
        return scores[j] is not None and quality[j] >= minimum
    groups = []
    for j in (2, 4, 6, 8):
        if not (valid(j) and valid(j+1) and (j, j+1) in edges):
            continue
        pair = [j, j+1]
        # Prefer the broad spacing hypothesis and lower residual gain.
        # Allow a center only when both endpoints differ from it.
        for k in (0, 1):
            if valid(k) and all((k, q) in edges for q in pair):
                pair = [k, *pair]
                break
        groups.append(pair)
    if groups:
        return max(groups, key=len)
    return next(([k] for k in range(10) if valid(k)), [])