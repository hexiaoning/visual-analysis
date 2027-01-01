"""Fit the geometry of sharp priors to one observed face without fading detail."""
import cv2
import numpy as np

from portrait_contour_969 import screen_route
from portrait_guided_prior_989 import select

CROP = np.s_[128:480, 80:432]
REGIONS = tuple(np.s_[y-128:y-40, x-80:x-80+w] for x, y, w in (
    (128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160)))


def _gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR image")
    return cv2.cvtColor(pic[CROP], cv2.COLOR_BGR2GRAY).astype('f')


def _grad(x):
    return cv2.Sobel(x, -1, 1, 0, scale=.125), cv2.Sobel(x, -1, 0, 1, scale=.125)


def _smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _unit(x):
    return x/np.sqrt(np.sum(x*x)+1.)


def target(gray, sigma):
    g = np.stack(_grad(_smooth(gray, sigma)), 2)
    return [_unit(g[s]) for s in REGIONS]


def objective(gray, reference, sigma):
    """Mean regional gradient cosine and its adjoint on the luminance image."""
    g = np.stack(_grad(_smooth(gray, sigma)), 2)
    d = np.zeros_like(g)
    value = 0.
    for s, t in zip(REGIONS, reference):
        length = np.sqrt(np.sum(g[s]*g[s])+1.)
        normalized = g[s]/length
        dot = np.sum(normalized*t)
        value += .25*dot
        d[s] += (.25/length)*(t-dot*normalized)
    dx = cv2.Sobel(d[:, :, 0], -1, 1, 0, scale=-.125)
    dy = cv2.Sobel(d[:, :, 1], -1, 0, 1, scale=-.125)
    return float(value), _smooth(dx+dy, sigma)


def admissible(flow):
    """Limit the local stretch of the piecewise bilinear sampling field."""
    if flow.shape != (352, 352, 2) or not np.isfinite(flow).all():
        return False
    dx, dy = np.diff(flow, axis=1), np.diff(flow, axis=0)
    xx = np.sum(dx*dx, axis=2)
    yy = np.sum(dy*dy, axis=2)
    bound = np.maximum(xx[1:], xx[:-1])+np.maximum(yy[:, 1:], yy[:, :-1])
    return bool(bound.max() <= .65**2 and np.sum(flow*flow, axis=2).max() <= 16**2)


def fit(observation, anchor, prior):
    """Two stages. Warp the original RGB prior only once for each hypothesis."""
    y, x = np.indices((352, 352), dtype='f')
    taper = np.clip(np.minimum.reduce([x, y, 351-x, 351-y])/40., 0., 1.)
    taper = (taper*taper*(3.-2.*taper))[:, :, None]
    grid = np.stack([x, y], 2)
    flow = np.zeros_like(grid)
    a, b, p = map(_gray, (observation, anchor, prior))
    outputs, history = [], []
    for sigma, radius, step, count in ((3.8, 10., 2.5, 5), (1.6, 5., 1.2, 7)):
        t = [.4*u+.6*v for u, v in zip(target(a, sigma), target(b, sigma))]
        channels = np.stack([p, *_grad(_smooth(p, .8))], 2)
        def evaluate(f):
            warped = cv2.remap(channels, grid+f, None, cv2.INTER_LINEAR)
            score, derivative = objective(warped[:, :, 0], t, sigma)
            return score, derivative[:, :, None]*warped[:, :, 1:]
        score, grad = evaluate(flow)
        start = score
        for _ in range(count):
            update = _smooth(grad, radius)
            scale = np.sqrt(np.sum(update*update, axis=2, keepdims=True))
            peak = float(scale.max())
            if peak < 1.e-11:
                break
            update = taper*update/np.maximum(.3*peak, scale)
            for size in (step, step*.5, step*.25, step*.125):
                trial = flow+size*update
                if not admissible(trial):
                    continue
                candidate, direction = evaluate(trial)
                if candidate > score+1.e-6:
                    score, grad, flow = candidate, direction, trial
                    break
            else:
                break
        pic = prior.copy()
        pic[CROP] = cv2.remap(prior[CROP], grid+flow, None, cv2.INTER_CUBIC)
        outputs.append(pic)
        history.append([start, score, float(np.linalg.norm(flow, axis=2).max())])
    return outputs, history


def candidates(bank, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected input, anchor and four priors")
    clean = screen_route(bank[0])[0]
    left, trace_a = fit(clean, bank[1], bank[2])
    right, trace_b = fit(clean, bank[1], bank[3])
    pics = np.stack([*bank[:2], left[0], right[0], left[1], right[1]])
    meta = select(clean, pics, [float(detect(q)) for q in pics[2:]])
    return pics, dict(meta, traces=[trace_a, trace_b])