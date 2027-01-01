"""Create full-size monochrome hypotheses from a subpixel model and three texture priors."""
import cv2
import numpy as np

from portrait_shared_observation_942 import project


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _rms(x):
    return np.sqrt(cv2.boxFilter(x*x, -1, (31, 31))+.25)


def transfer(guide, anchor):
    """Only accept strong model texture on edges supported at both resolutions."""
    x = guide.astype(np.float32)
    y = anchor.astype(np.float32)
    dx, dy = (q-_blur(q, 4.) for q in (x, y))
    ax, ay = (_blur(q, 2.)-_blur(q, 9.) for q in (x, y))
    support = cv2.boxFilter(ax*ay, -1, (31, 31))/(_rms(ax)*_rms(ay))
    strength = np.clip(support, 0., 1.)
    # Preserve the predicted subpixel structure, adding novel fine edges locally.
    residual = dy-.55*dx
    scale = np.minimum(1.2, (1.45*_rms(dx)+1.5)/_rms(residual))
    return x+(.3+.65*strength)*scale*residual


def render(obs, levels, predictions, priors):
    if (predictions.shape != (9, 128, 128) or not np.isfinite(predictions).all()
            or priors.shape != (3, 512, 512) or priors.dtype != np.uint8):
        raise ValueError("Expected nine subpixel views and three texture priors")
    out = []
    for i, p in enumerate(predictions):
        guide = cv2.resize(p, (512, 512), interpolation=cv2.INTER_CUBIC)
        if i == 0:
            out.append(project(obs, levels, np.rint(guide).clip(0, 255).astype(np.uint8)))
        y = transfer(guide, priors[i % 3])
        out.append(project(obs, levels, np.rint(y).clip(0, 255).astype(np.uint8)))
    return np.stack(out)


def select(scores, sharpness, different):
    """Choose an evidence-supported anchor then keep distinct alternatives."""
    g, s = np.asarray(scores), np.asarray(sharpness)
    if (g.shape != (14,) or s.shape != g.shape or not np.isfinite([g, s]).all()
            or (s < 0).any()):
        raise ValueError("Expected fourteen finite measurements")
    # Slots 0 and 4 are interpolation and texture-free controls.
    valid = [j for j in range(1, 14) if j != 4 and g[j] >= .55 and
             s[j] >= .8*s[1] and s[j] > 0.]
    order = sorted(valid, key=lambda j: -g[j]*min(s[j], s[1]))
    keep = []
    for j in order:
        if all(different(j, k) for k in keep):
            keep.append(j)
    return keep


def detail_preserving_views(obs, levels, pictures):
    """Retain the anchor's local contrast while nudging contours toward the prediction."""
    if pictures.shape != (14, 512, 512) or pictures.dtype != np.uint8:
        raise ValueError("Expected a complete bank")
    views = list(pictures[:5])
    for i, q in enumerate(pictures[5:]):
        anchor = pictures[1+i % 3].astype('f')
        shade = _blur(anchor, 6.)
        a = anchor-shade
        b = q.astype('f')-_blur(q.astype('f'), 6.)
        blend = .55*a+.45*b
        gain = np.clip(_rms(a)/_rms(blend), .85, 1.6)
        enhanced = shade+gain*blend
        views.append(project(obs, levels, np.rint(enhanced).clip(0, 255).astype(np.uint8)))
    return np.stack(views)


def retain_anchor(fit, sharp, different):
    """Preserve a sharp baseline and add only distinct predictions."""
    if (len(fit) != 14 or len(sharp) != 14 or not np.isfinite([fit, sharp]).all()
            or np.min(sharp) < 0):
        raise ValueError("Expected measurements for fourteen views")
    if sharp[1] <= 0. or fit[1] <= 0.:
        return []
    keep = [1]
    for j in sorted(range(2, 14), key=lambda k: -fit[k]*min(sharp[k], sharp[1])):
        if j == 4 or fit[j] < max(.45, fit[1]-.04) or sharp[j] < .85*sharp[1]:
            continue
        if all(different(j, k) for k in keep):
            keep.append(j)
    return keep
