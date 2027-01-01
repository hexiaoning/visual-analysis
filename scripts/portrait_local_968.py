"""Single-input local motion hypotheses on a common sharpened midpoint."""
import cv2
import numpy as np

from portrait_quadratic_966 import basis as initial, blur
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


REGIONS = ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160))


def patches(stack):
    return [stack[:, y:y+88, x:x+w] for x, y, w in REGIONS]


def basis(source, model):
    center, stack, _, rms = initial(source, model)
    g = blur(stack[0], 2.)
    gx, gy = [cv2.Sobel(g, -1, j, 1-j, scale=.125) for j in (1, 0)]
    stack = np.stack([*stack[:4], *stack[4::2], gx, gy, gx-blur(gx, 4.), gy-blur(gy, 4.)])
    context = []
    for region in patches(stack):
        scales = np.log(.1+region.std((1, 2)))
        dot = np.mean(region[4:8, None]*region[None, 8:10], axis=(2, 3))
        corr = dot / np.exp(scales[4:8, None]+scales[None, 8:10])
        context.append(np.concatenate([scales, corr.ravel()]))
    return center, stack, np.stack(context), rms


def gram(stack, refs):
    if stack.shape != (12, 512, 512) or refs.shape != (4, 512, 512):
        raise ValueError("Expected 12 signals and 4 references")
    planes = []
    for p in np.concatenate([stack, refs.astype('f')]):
        a, b, c, d = [blur(p, s) for s in (1., 2.5, 6., 12.)]
        planes.append([p-a, a-b, b-c, c-d])
    blocks = []
    for band in np.stack(planes).transpose(1, 0, 2, 3):
        values = [q.reshape(16, -1) for q in patches(band)]
        blocks.append([q@q.T/q.shape[1] for q in values])
    return np.stack(blocks, axis=1)


def blend():
    y, x = np.mgrid[:512, :512].astype('f')
    masks = np.stack([np.exp(-.5*(((x-a-w/2)/(.47*w))**2+((y-b-44)/42.)**2))
                      for a, b, w in REGIONS])
    return masks/np.maximum(masks.sum(0), .50)


def coefficients(context, params):
    x = np.clip((context-params['mean'])/params['scale'], -3., 3.)
    return params['limits']*np.tanh(params['bias']+np.einsum('ri,ijk->rjk', x, params['weight']))


def render(center, stack, weights):
    if weights.shape != (4, 2, 8) or not np.isfinite(weights).all():
        raise ValueError("Expected two directions per region")
    field = (weights@stack[4:].reshape(8, -1)).reshape(4, 2, 512, 512)
    shift = (blend()[:, None]*field).sum(0)
    main = center.astype('f')+(.45*stack[2]+.25*stack[3])[..., None]
    delta = 42.*np.tanh(shift/42.)
    variants = np.stack([-delta[0], delta[0], -delta[1], delta[1]])
    return np.rint(main+variants[..., None]).clip(0, 255).astype(np.uint8)


def candidates(source, model, params):
    center, stack, context, error = basis(source, model)
    weights = coefficients(context, params)
    pics = np.stack([source, center, *render(center, stack, weights)])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    sim = feat@feat[0]
    sharp = [float(edge_strength(q)) for q in pics]
    distinct = distinct_views(pics, source)
    ids = [1]
    for j in (2, 3, 4, 5):
        if (sim[j] >= .55 and .90*sharp[1] <= sharp[j] <= 2.*sharp[1]
                and all(distinct(j, k) for k in ids)):
            ids.append(j)
    return pics, dict(ids=ids, fit=sim.tolist(), edge=sharp, rms=error, weights=weights.tolist())