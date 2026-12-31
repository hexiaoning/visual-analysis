"""Inject portrait detail supported by observed local contrast and a second rendering."""
import cv2
import numpy as np


def _luma(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned 512px BGR8")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')


def _pool(x, r):
    return cv2.boxFilter(x, -1, (2*r+1, 2*r+1), borderType=cv2.BORDER_REFLECT_101)


def _smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _support(base, guide, other, radius):
    # Estimate how much local contrast in the guide survives in the observation.
    x, y, z = [_smooth(a, radius/4) for a in (base, guide, other)]
    a, b, c = [_pool(q, radius) for q in (x, y, z)]
    xx = np.maximum(_pool(x*x, radius)-a*a, 0.)
    yy = np.maximum(_pool(y*y, radius)-b*b, 0.)
    zz = np.maximum(_pool(z*z, radius)-c*c, 0.)
    xy = _pool(x*y, radius)-a*b
    yz = _pool(y*z, radius)-b*c
    agreement = np.clip(yz/np.sqrt((yy+2.)*(zz+2.)), 0., 1.)
    fit = np.clip(xy/np.sqrt((xx+2.)*(yy+2.)), 0., 1.)
    slope = np.sqrt((xx+16.)/(yy+16.)).clip(.55, 1.35)
    return _pool(fit*agreement, radius//2), slope


def guided_versions(base, guide, other):
    """Return conservative, strong and low-frequency-anchored variants."""
    x, y, z = [_luma(im) for im in (base, guide, other)]
    delta = np.zeros_like(x)
    accent = np.zeros_like(x)
    last_x, last_y = x, y
    for radius, weight in ((5, 1.), (11, .85), (23, .6)):
        low_x, low_y = _smooth(x, radius/3), _smooth(y, radius/3)
        support, slope = _support(x, y, z, radius)
        dx, dy = last_x-low_x, last_y-low_y
        delta += weight*support*(slope*dy-dx)
        accent += weight*support*dy
        last_x, last_y = low_x, low_y
    # Preserve the base's color. Predicted high-frequency detail is never
    # used to infer chroma, particularly on the shadow-normalized path.
    source = base.astype('f')
    result = []
    for d in (.65*delta, delta+.25*accent, (y-last_y)-(x-last_x)):
        result.append(np.rint(source+d[..., None]).clip(0, 255).astype('uint8'))
    return result


def shadow_tone(base, guide, other):
    """Fit a bounded local exposure to the two guides without copying their edges."""
    x, y, z = [_luma(pic) for pic in (base, guide, other)]
    mean = _smooth(x, 12.)
    target = _smooth(.5*(y+z), 12.)
    # Reduce saturation in deep shadows. The guide is monochrome here.
    chroma = base.astype('f')-x[..., None]
    tonal = x+.85*(target-mean)
    factor = np.clip((mean+12.)/(target+12.), .15, 1.)
    return np.rint(tonal[..., None]+chroma*factor[..., None]).clip(0, 255).astype('uint8')


def consensus(base, first, second):
    """Moderate the conservative correction with equal mirror weights."""
    a = guided_versions(base, first, second)[0].astype('f')
    b = guided_versions(base, second, first)[0].astype('f')
    origin = base.astype('f')
    return np.rint(origin+.75*(.5*(a+b)-origin)).clip(0, 255).astype('uint8')
