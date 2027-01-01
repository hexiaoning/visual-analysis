"""Learn full-face alternatives via quadratic image statistics of a fixed basis."""
import cv2
import numpy as np

from portrait_angular_953 import restore_midpoint
from portrait_branches import measured_features
from portrait_directional_pair import hypotheses
from portrait_guided_phase import edge_strength
from portrait_motion_inverse import structural_band, offset, translate
from portrait_retain_anchor import distinct_views


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def basis(source, model):
    center, motion, rms = restore_midpoint(source)
    raw, mid = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (source, center)]
    stack = [mid, raw-mid, mid-blur(mid, 1.), blur(mid, 1.)-blur(mid, 3.)]
    axes = hypotheses(source, model)
    reference = structural_band(source)
    for _, prediction, _, _ in axes:
        views = []
        for j in (0, 3):
            diff = cv2.resize(prediction[j], (512, 512), interpolation=cv2.INTER_CUBIC)
            q = np.rint(source.astype('f')+diff[..., None]).clip(0, 255).astype(np.uint8)
            shift = offset(reference, structural_band(q))
            views.append(translate(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY).astype('f'), -np.array(shift)))
        odd = (views[1]-views[0])*.5
        stack.extend([odd-blur(odd, 12.), odd-blur(odd, 2.)])
    roi = np.s_[164:412, 116:396]
    condition = [np.log(.1+q[roi].std()) for q in stack[1:]]
    condition.extend([rms, np.linalg.norm(motion[:2]), np.linalg.norm(motion[2:])])
    return center, np.stack(stack), np.asarray(condition, 'f'), rms


def gram(stack, refs):
    """Band and gradient Gram matrices over all four facial regions at once."""
    if refs.shape != (4, 512, 512) or stack.shape != (12, 512, 512):
        raise ValueError("Expected twelve planes and four references")
    mask = np.zeros((512, 512), bool)
    for x, y, w in [(128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160)]:
        mask[y:y+88, x:x+w] = True
    signals = [[], [], [], []]
    for p in np.concatenate([stack, refs.astype('f')]):
        a, b, c = [blur(p, k) for k in (1., 2.5, 6.)]
        for layer, q in zip(signals, [p-a, a-b, b-c]):
            layer.append(q[mask])
        g = blur(p, 1.6)
        signals[3].append(np.concatenate([cv2.Sobel(g, -1, i, 1-i)[mask] for i in (1, 0)]))
    return np.stack([q@q.T/q.shape[1] for q in map(np.stack, signals)])


def coefficients(context, params):
    x = np.clip((context-params['mean'])/params['scale'], -3., 3.)
    h = params['bias']+np.tensordot(x, params['weight'], axes=1)
    return np.tanh(h)*params['limits']


def candidates(source, model, params):
    center, stack, context, error = basis(source, model)
    weights = coefficients(context, params)
    delta = (weights@stack[1:].reshape(11, -1)).reshape(-1, 512, 512)
    out = center.astype('f')+np.clip(delta[..., None], -48., 48.)
    pics = np.stack([source, center, *np.rint(out).clip(0, 255).astype(np.uint8)])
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