"""Single-input portrait proposals with locally supported, subcell edge profiles."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for


def blur(x, width):
    return cv2.GaussianBlur(x, (0, 0), width)


def gradient(y):
    return np.stack([cv2.Sobel(y, -1, j, 1-j, scale=.125) for j in (1, 0)], -1)


def profiles(obs, prior):
    """Adjust only luminance. Use local agreement with measured coarse contours."""
    cam = camera_for(obs)
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError('expected a 512px BGR8 portrait')
    base = cam.project_smooth(obs, prior)
    yield base
    y = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype('f')
    observed = cv2.resize(cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY).astype('f'),
                          (512, 512), interpolation=cv2.INTER_CUBIC)
    g = gradient(blur(observed, cam.scale*.20))
    strength = np.sqrt((g*g).sum(-1) + .09)
    normal = g/strength[..., None]
    h = gradient(blur(y, 1.6))
    # Only support edges in the same direction and with the same polarity.
    agreement = np.clip((h*normal).sum(-1)/np.sqrt((h*h).sum(-1)+1.), 0., 1.)
    support = blur(agreement, 2.)
    # Within a small area, locate the centroid of supported detail along
    # the measured normal. The signed distance defines a family of step edges.
    mass = np.maximum(0., (h*normal).sum(-1))
    sigma = cam.scale*.43
    density = blur(mass, sigma)
    offset = sigma**2*(normal*gradient(density)).sum(-1)/(density+.10)
    slope = np.clip(2.*density/(strength+.1), 0., 2.)
    low = blur(y, 3.5)
    lower = blur(y, 7.)
    texture = y-low
    detail = low-lower
    target = base.astype('f')
    for width, bias, amount in ((1., 0., .5), (1.8, 0., .85), (.75, 0., 1.),
                                (1., -1.5, .85), (1., 1.5, .85), (2.5, 0., 1.)):
        edge = -np.tanh((offset-bias)/width)*density*sigma*slope
        band = edge-blur(edge, 4.)
        adjusted = (1.-amount)*texture + amount*((.16+.55*support)*texture
                    + (.28+.48*support)*band - .55*(1.-support)*detail)
        draft = np.uint8(np.rint(target+(adjusted-texture)[..., None]).clip(0, 255))
        yield cam.project_smooth(obs, draft)


def partial_volume(obs, width=1.4):
    """Fit two endpoint intensities and a signed edge intercept per measured cell.

    The intercept inverts the integrated soft step, not its center value.
    A tent window overlaps the estimates to avoid cell boundary seams.
    """
    cam = camera_for(obs)
    if not np.isfinite(width) or not .5 <= width <= 4.:
        raise ValueError("invalid edge width")
    s = cam.scale
    y = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY).astype('f')
    g = gradient(y)
    strength = np.sqrt((g*g).sum(-1))
    n = g / np.maximum(strength[..., None], .001)
    row, col = np.indices(y.shape, dtype='f')

    def sample(sign):
        return cv2.remap(y, col+sign*n[..., 0], row+sign*n[..., 1],
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

    low = np.minimum(y, sample(-1.))
    high = np.maximum(y, sample(1.))
    span = high-low
    fraction = np.clip((y-low)/np.maximum(span, 1.), .015, .985)
    # Penalize competing orientations in a 3x3 patch.
    tensor = blur(np.stack([g[..., 0]**2-g[..., 1]**2, 2*g[..., 0]*g[..., 1]], -1), .8)
    coherence = np.linalg.norm(tensor, axis=2)/(blur(strength**2, .8)+16.)
    reliability = np.minimum(1., span/32.)*coherence
    projection = []
    for j in range(4):
        for i in range(4):
            projection.append((n[..., 0]*(i-1.5)+n[..., 1]*(j-1.5))*(s/4.))
    grid = np.stack(projection)
    a, b = np.full_like(y, -s), np.full_like(y, s)
    for _ in range(11):
        mid = (a+b)*.5
        value = .5+.5*np.tanh((grid-mid)/width).mean(0)
        a, b = np.where(value > fraction, mid, a), np.where(value > fraction, b, mid)
    step = (a+b)*.5
    raw = cv2.resize(obs.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    lum = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    result = np.zeros_like(lum)
    v, u = (np.indices(lum.shape, dtype='f')+.5)/s-.5
    for iy in (0, 1):
        for ix in (0, 1):
            x = np.clip(np.floor(u).astype(int)+ix, 0, len(obs)-1)
            z = np.clip(np.floor(v).astype(int)+iy, 0, len(obs)-1)
            dx, dy = u-x, v-z
            wx = u-np.floor(u)
            wy = v-np.floor(v)
            h = s*(dx*n[z, x, 0]+dy*n[z, x, 1])-step[z, x]
            estimate = low[z, x]+span[z, x]*(.5+.5*np.tanh(h/width))
            w = (wx if ix else 1.-wx)*(wy if iy else 1.-wy)*reliability[z, x]
            result += w*(estimate-lum)
    draft = np.uint8(np.rint(raw+result[..., None]).clip(0, 255))
    return cam.project_smooth(obs, draft)