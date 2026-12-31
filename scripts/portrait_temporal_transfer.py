"""Transport sharp detail only along edges supported by a temporal hypothesis."""
import cv2
import numpy as np


def _smooth(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _plane(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')


def _unit(x):
    b = _smooth(x, 2.)-_smooth(x, 14.)
    return np.clip(128.+46.*b/np.sqrt(16.+_smooth(b*b, 12.)), 0, 255).astype('uint8')


def transport(source, target):
    """Register common structures and suppress inconsistent forward/inverse flow."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (source, target)):
        raise ValueError("Expected two BGR8 portraits")
    a, b = _unit(_plane(target)), _unit(_plane(source))
    def flow(p, q):
        net = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        net.setFinestScale(1)
        return _smooth(net.calc(p, q, None), 6.)
    y, x = np.indices((512, 512), dtype='f')
    fwd = flow(a, b)
    grid = np.stack([x, y], -1)+fwd
    rev = cv2.remap(flow(b, a), grid, None, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    trust = 1./(1.+np.sum((fwd+rev)**2, 2)/16.)
    mapped = cv2.remap(source, grid, None, cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
    return mapped, trust


def agreement(a, b, radius):
    """Local signed edge agreement, ignoring inverted or orthogonal edges."""
    def grad(z):
        z = _smooth(z, radius)
        return np.stack([cv2.Sobel(z, -1, j, 1-j, scale=.125) for j in (0, 1)], 2)
    x, y = grad(a), grad(b)
    def dot(g, h):
        return _smooth((g*h).sum(2), radius*2.)
    return np.clip(dot(x, y)/np.sqrt((.04+dot(x, x))*(.04+dot(y, y))), 0., 1.)


def transfer(source, target, trust, strength=1.):
    """Split the aligned luma residual and gate each scale by coarser edges."""
    if (any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (source, target))
            or trust.shape != (512, 512) or not np.isfinite(trust).all()
            or not 0 <= strength <= 2 or trust.min() < 0 or trust.max() > 1):
        raise ValueError("Invalid aligned detail inputs")
    a, b = _plane(source), _plane(target)
    diff = a-b
    correction = np.zeros_like(a)
    last = diff
    for sigma, factor in ((1.4, 1.), (3.5, .8), (8., .55)):
        nxt = _smooth(diff, sigma)
        weight = agreement(a, b, max(2., sigma))
        correction += (last-nxt)*weight*factor
        last = nxt
    change = np.clip(correction*trust*strength, -48., 48.)
    return np.clip(np.rint(target+change[..., None]), 0., 255.).astype('uint8')
