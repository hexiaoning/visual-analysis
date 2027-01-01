"""Constrain predicted facial transitions using signed observed edge profiles."""
import cv2
import numpy as np


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def gradient(luma):
    g = blur(luma, 1.8)
    return np.stack([cv2.Sobel(g, -1, j, 1-j, scale=.125) for j in (1, 0)], -1)


def normal_map(observed, generated):
    """Measure a displacement along a visible edge only, with a zero-motion prior."""
    raw, prior = gradient(observed), gradient(generated)
    strength = np.sqrt((raw*raw).sum(2)+1.)
    normal = raw/strength[..., None]
    y, x = np.indices(raw.shape[:2], dtype='f')
    grid = np.stack((x, y), -1)
    if np.array_equal(observed, generated):
        return grid
    energy = blur((raw*raw).sum(2), 3.)
    best = np.full_like(strength, .25)
    offset = np.zeros_like(strength)
    zero = None
    for step in (0, -1, 1, -2, 2, -4, 4, -6, 6):
        g = cv2.remap(prior, grid+step*normal, None, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
        power = blur((g*g).sum(2), 3.)
        match = blur((g*raw).sum(2), 3.)/np.sqrt((energy+1.)*(power+1.))
        if not step:
            zero = match
        score = match-.004*step*step
        offset[score > best] = step
        best = np.maximum(best, score)
    conf = np.clip(3.*(best-np.maximum(.25, zero)), 0., 1.)
    flow = blur((offset*conf)[..., None]*normal, 2.7)
    slope = np.hypot(*[np.linalg.norm(np.diff(flow, axis=i), axis=2).max() for i in (0, 1)])
    return grid+flow*np.float32(min(1., .8/max(.001, slope)))


def variants(clean, prior, *, screen=False):
    """Ablations of the same hypothesis, never separate identities."""
    for p in (clean, prior):
        if p.shape != (512, 512, 3) or p.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR crops")

    def y(p):
        return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')

    raw = y(clean)
    coords = normal_map(raw, y(prior))
    warped = cv2.remap(prior, coords, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

    def detail(im):
        if screen:
            return im
        luma = y(im)
        a, b = gradient(raw), gradient(luma)
        energy = blur((a*a).sum(2), 3.)
        power = blur((b*b).sum(2), 3.)
        agreement = blur((a*b).sum(2), 3.)/np.sqrt((energy+1.)*(power+1.))
        trust = np.clip((agreement-.1)*1.5, 0., 1.)*np.clip(energy/6., 0., 1.)
        # Transfer only signed transitions. Suppress excessive decoder texture.
        measured = blur(raw, .65)-blur(raw, 2.4)
        high = luma-blur(luma, 2.4)
        delta = - .7*(luma-blur(luma, 1.15)) + trust*(1.5*measured-.42*high)
        return np.rint(im.astype('f')+delta[..., None]).clip(0, 255).astype('uint8')
    return np.stack([prior, warped, detail(prior), detail(warped)])