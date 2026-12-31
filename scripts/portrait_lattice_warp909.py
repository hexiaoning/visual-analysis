"""Bounded portrait deformation from local band-pass correspondences."""
import cv2
import numpy as np

# The control lattice lies on pixel centers (31.5, 95.5, ..., 479.5).
_GRID = np.stack(np.meshgrid(np.arange(512), np.arange(512)), -1).astype('f')


def _band(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned 512px BGR bytes")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    return cv2.GaussianBlur(y, (0, 0), 2.)-cv2.GaussianBlur(y, (0, 0), 10.)


def lattice(target, source):
    """Return offsets into source. Weak or ambiguous patches vote less."""
    x, y = [_band(a) for a in (target, source)]
    raw = np.zeros((8, 8, 3), 'f')
    for j in range(1, 7):
        for i in range(1, 7):
            v, u = j*64+32, i*64+32
            region = x[v-40:v+40, u-40:u+40]
            if region.std() < .8:
                continue
            table = cv2.matchTemplate(y[v-56:v+56, u-56:u+56], region,
                                      cv2.TM_CCOEFF_NORMED)
            _, peak, _, (a, b) = cv2.minMaxLoc(table)
            if peak < .35 or not 0 < min(a, b, 32-a, 32-b):
                continue

            def refine(lo, hi):
                return np.clip(.5*(hi-lo)/max(2*peak-lo-hi, 1.e-6), -.5, .5)

            dx = a-16+refine(table[b, a-1], table[b, a+1])
            dy = b-16+refine(table[b-1, a], table[b+1, a])
            table[max(0, b-5):b+6, max(0, a-5):a+6] = -1
            weight = min(1., (peak-table.max())*12)*min(1., (peak-.35)*3)
            raw[j, i] = dx*weight, dy*weight, weight
    smoothed = cv2.GaussianBlur(raw, (3, 3), .68, borderType=cv2.BORDER_CONSTANT)
    return smoothed[..., :2]/(.075+smoothed[..., 2:])


def warp(source, field, strength=1.):
    if (source.shape != (512, 512, 3) or source.dtype != np.uint8
            or field.shape != (8, 8, 2) or not np.isfinite(field).all()
            or np.max(np.abs(field)) > 16 or not -1 <= strength <= 1):
        raise ValueError("Invalid portrait or control field")
    mapping = _GRID + cv2.resize(field.astype('f'), (512, 512))*strength
    return cv2.remap(source, mapping, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def contour_gain(image, strength):
    """Add midband contrast along coherent edges, attenuating flat-field noise."""
    if not 0 <= strength <= 2:
        raise ValueError("Invalid gain")
    _band(image)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')

    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    sm = blur(y, 1.2)
    dx, dy = (cv2.Sobel(sm, -1, j, 1-j, scale=.125) for j in (1, 0))
    xx, xy, yy = (blur(z, 3.) for z in (dx*dx, dx*dy, dy*dy))
    energy = xx+yy
    coherence = np.sqrt((xx-yy)**2+4*xy**2)/(energy+.25)
    delta = (.3+.7*coherence)*(blur(y, .68)-blur(y, 2.45))
    delta = strength*delta - .4*(y-blur(y, .68))
    return np.rint(image+delta.clip(-24, 24)[..., None]).clip(0, 255).astype('uint8')
