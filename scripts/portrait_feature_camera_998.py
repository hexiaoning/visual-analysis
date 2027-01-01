"""Local exposure fitting for two eyes, nose and mouth on an aligned crop."""
from functools import lru_cache

import cv2
import numpy as np

from portrait_camera_979 import pixels, screen_route
from portrait_guided_prior_989 import select

REGIONS = ((192, 236, 64), (320, 236, 64), (256, 312, 60), (256, 374, 80))


def field(image):
    sm = cv2.GaussianBlur(image, (0, 0), 1.15)
    return np.stack([cv2.Sobel(sm, -1, j, 1-j, scale=.125) for j in (1, 0)], -1)


def exposure(length, theta, sigma):
    if not (0 <= length <= 48 and np.isfinite(theta) and .3 <= sigma <= 8.):
        raise ValueError("Invalid exposure")
    r = int(np.ceil(length/2+3*sigma))
    line = np.zeros((2*r+1, 2*r+1), 'f')
    offsets = np.linspace(-.5, .5, 97)*length
    x = r+np.cos(theta)*offsets
    y = r+np.sin(theta)*offsets
    for i in (np.floor(x), np.floor(x)+1):
        for j in (np.floor(y), np.floor(y)+1):
            np.add.at(line, (j.astype(int), i.astype(int)), (1.-abs(i-x))*(1.-abs(j-y)))
    kernel = cv2.GaussianBlur(line, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return kernel/kernel.sum()


@lru_cache(maxsize=1)
def library():
    params = [(0., 0., s) for s in (1., 3., 6.)]
    params.extend((float(length), k*np.pi/12., 1.5) for length in (9, 19, 35) for k in range(12))
    return [(p, exposure(p[0]/2., p[1], p[2]/2.)) for p in params]


def fit_cameras(observed, prior):
    """Shared trial blurs, independent offsets and scores per feature."""
    if any(x.shape != (512, 512) or x.dtype != np.float32 for x in (observed, prior)):
        raise ValueError("Expected two aligned luminance planes")
    def reduce(x):
        return cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA)
    target = field(reduce(observed))
    sharp = reduce(prior)
    best = [(-1., (0., 0., 1.), 0, 0)]*4
    yy, xx = np.indices((17, 17))
    penalty = .00085*((xx-8)**2+(yy-8)**2)
    for params, kernel in library():
        candidate = field(cv2.filter2D(sharp, -1, kernel))
        for i, (x, y, w) in enumerate(REGIONS):
            a, b, r = x//2, y//2, w//2
            key = target[b-22:b+22, a-r:a+r]
            area = candidate[b-30:b+30, a-r-8:a+r+8]
            scores = cv2.matchTemplate(area, key, cv2.TM_CCORR_NORMED)-penalty
            _, peak, _, (u, v) = cv2.minMaxLoc(scores)
            if peak > best[i][0]:
                best[i] = (float(peak), params, 2*(u-8), 2*(v-8))
    return best


def refine(source, prior, kernel):
    """Backproject the observable residual, retaining prior texture in weak bands."""
    p = prior.copy()
    for _ in range(4):
        residual = source-cv2.filter2D(p, -1, kernel)
        step = cv2.filter2D(np.clip(residual, -40., 40.), -1, kernel)
        p = np.clip(p+.85*step, 0., 255.)
    return p


def restore(clean, anchor, prior):
    def gray(pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected BGR8 aligned portraits")
        return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    obs, base, sharp = map(gray, (clean, anchor, prior))
    cameras = fit_cameras(obs, sharp)
    delta = np.zeros_like(obs)
    weight = np.zeros_like(obs)
    for (x, y, w), (score, params, dx, dy) in zip(REGIONS, cameras):
        # Padding covers the longest exposure and prevents filter seams.
        def region(a, b):
            return np.s_[b-86:b+86, a-w-40:a+w+40]
        r = region(x, y)
        candidate = sharp[region(x+dx, y+dy)]
        target = obs[r]
        tone = cv2.GaussianBlur(target-candidate, (0, 0), 14.)
        p = refine(target, candidate+tone, exposure(*params))
        v, u = np.indices(p.shape, dtype='f')
        taper = np.clip((w+24-abs(u-w-40))/30, 0., 1.)*np.clip((62-abs(v-86))/28, 0., 1.)
        trust = np.clip((score-.12)/.52, 0., 1.)
        delta[r] += taper*trust*(p-base[r])
        weight[r] += taper
    change = np.clip(delta/np.maximum(1., weight), -60., 60.)
    return [pixels(anchor.astype('f')+scale*change[..., None]) for scale in (.38, 1.)], cameras


def candidates(bank, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected an input, boundary estimate and four prior images")
    clean = screen_route(bank[0])[0]
    a, c = restore(clean, bank[1], bank[2])
    b, d = restore(clean, bank[1], bank[3])
    pics = np.stack([*bank[:2], a[0], b[0], a[1], b[1]])
    meta = select(clean, pics, [float(detect(p)) for p in pics[2:]])
    return pics, dict(meta, cameras=[c, d])