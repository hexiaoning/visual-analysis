"""Estimate exposure length from directional edge spread on a curved face."""
import cv2
import numpy as np

from portrait_relative_motion_1069 import field, sequence


def depth():
    v, u = np.indices((512, 512), dtype='f')
    radius = ((u-256)/174)**2+((v-267)/220)**2
    nose = np.exp(-((u-256)/33)**2-((v-313)/43)**2)
    return cv2.GaussianBlur(np.sqrt(np.maximum(1-radius, 0)), (0, 0), 7)+.22*nose


def lengths(pic, valid, direction):
    """Estimate projected box widths from narrow and wide derivative responses."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or valid.shape != pic.shape[:2]:
        raise ValueError("expected supported 512px BGR8")
    d = np.asarray(direction, dtype='f')
    if d.shape != (2,) or not np.isfinite(d).all() or np.linalg.norm(d) < .01:
        raise ValueError("invalid axis")
    dx, dy = d/np.linalg.norm(d)
    def gradient(s):
        x = cv2.GaussianBlur(pic.astype('f'), (0, 0), s)
        return [cv2.Sobel(x, -1, j, 1-j, scale=.125) for j in (1, 0)]
    a, b = gradient(2.)
    c, e = gradient(9.)
    k = np.argmax(c*c+e*e, axis=2)[..., None]
    a, b, c, e = [np.take_along_axis(x, k, axis=2)[..., 0] for x in (a, b, c, e)]
    strength = np.hypot(c, e)
    dot = np.abs(c*dx+e*dy)/(strength+.0001)
    # Search local derivative maxima along the normal, not along the edge.
    v, u = np.indices(strength.shape, dtype='f')
    good = (strength > .8) & (dot > .75) & (a*c+b*e > 0)
    for sign in (-1, 1):
        good &= strength >= cv2.remap(strength, u+sign*dx*3, v+sign*dy*3, cv2.INTER_LINEAR)
    good &= cv2.erode(valid.astype('f'), np.ones((45, 45), 'uint8')) > .999
    good &= (v > 115) & (v < 444) & (abs(u-256) < 213)
    # Analytic response of a box-convolved step with 1.5px optical spread.
    from math import erf
    width = np.arange(1., 51.)
    ratio = [erf(w/(2*np.sqrt(2*(81+2.25))))/erf(w/(2*np.sqrt(2*(4+2.25)))) for w in width]
    measured = strength/(np.hypot(a, b)+.001)
    span = np.interp(measured[good], ratio, width)/dot[good]
    z = depth()[good]
    def robust(mask):
        values = span[mask]
        return float(np.median(values)) if len(values) >= 12 else None
    return robust(z < .48), robust(z > .72)


def generate(raw, valid, base):
    vector = np.median(field(raw)[205:389, 155:357], axis=(0, 1))
    if np.linalg.norm(vector) < .1:
        return np.stack([base]), {}
    outer, inner = lengths(raw, valid, vector)
    size = float(np.linalg.norm(vector))
    core = np.clip(inner if inner is not None else size, 5., 40.)
    rim = np.clip(outer if outer is not None else core, 2., core)
    z = depth()
    out = [base]
    errors = []
    for span in (np.full_like(z, core), rim+(core-rim)*z, size*z):
        flow = (span[..., None]*(vector/size)).astype('f')
        pics, err = sequence(raw, base, flow)
        pics[:, valid < 1] = raw[valid < 1]
        out.extend(pics[:1] if not errors else pics)
        errors.append(err)
    return np.stack(out), dict(outer=outer, inner=inner, spectral=size,
                               vector=vector.tolist(), errors=errors)