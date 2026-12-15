"""Low-frequency separation from the local gradient agreement of two layers."""
import cv2
import numpy as np

from portrait_screen_hypotheses import blur


def _gradient(z):
    return np.roll(z, -1, axis=1)-z, np.roll(z, -1, axis=0)-z


def _integrate(gx, gy):
    """Least-squares projection onto a gradient field with zero DC."""
    n = len(gx)
    gx[:, -1] = 0.
    gy[-1] = 0.
    rhs = -gx-gy
    rhs[:, 1:] += gx[:, :-1]
    rhs[1:] += gy[:-1]
    modes = 4*np.sin(np.pi*np.arange(n)/(2*n))**2
    inverse = 1./np.maximum(modes[None, :]+modes[:, None], 1.e-8)
    inverse[0, 0] = 0.
    return cv2.idct(cv2.dct(rhs)*inverse.astype(np.float32))


def balance(raw, pair):
    """Redistribute shading while preserving the byte-space average."""
    first, second = pair
    y = raw.astype(np.float32).mean(2)
    diff = (first.astype(np.float32)-second).mean(2)*.5
    smooth = blur(diff, 1.)
    dx, dy = _gradient(blur(y, 1.))
    ex, ey = _gradient(smooth)
    power = blur(dx*dx+dy*dy+ex*ex+ey*ey, 3.)+.12
    weight = blur(2.*(dx*ex+dy*ey), 3.)/power
    # Only borrow broad shading. Retain the two original mean levels
    # before rounding and make a small correction for lost contour contrast.
    field = _integrate(dx*weight, dy*weight)
    shading = blur(field-smooth+smooth.mean(), 21.)
    contrast = blur(diff-blur(diff, 25.), 2.)
    headroom = np.minimum(np.minimum(first, second), 255-np.maximum(first, second))
    bound = headroom.min(2).astype(np.float32)
    shift = np.rint(np.clip(.34*shading+.05*contrast, -bound, bound))
    return np.uint8(first+shift[..., None]), np.uint8(second-shift[..., None])
