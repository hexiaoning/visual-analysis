"""Align two generated priors with the predicted boundary field of a single crop."""
import cv2
import numpy as np

from portrait_branches import measured_features
from portrait_camera_979 import ROI, blur, pixels
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def field(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected 512px BGR bytes")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    y = blur(y, 2.)-blur(y, 12.)
    return y/np.sqrt(blur(y*y, 8.)+16.)


def displacement(left, right):
    """Find local shifts with a preference for small and unambiguous matches."""
    vectors = np.zeros((15, 15, 2), 'f')
    weights = np.zeros((15, 15), 'f')
    yy, xx = np.mgrid[-12:13, -12:13]
    penalty = .0008*(xx*xx+yy*yy)
    for j in range(1, 14):
        for i in range(1, 14):
            x, y = 32*(i+1), 32*(j+1)
            patch = left[y-24:y+24, x-24:x+24]
            search = right[y-36:y+36, x-36:x+36]
            scores = cv2.matchTemplate(search, patch, cv2.TM_CCORR_NORMED)
            v, u = np.unravel_index(np.argmax(scores-penalty), scores.shape)
            vectors[j, i] = u-12, v-12
            weights[j, i] = max(0., float(scores[v, u])-.35)**2
    # The samples are centered at 32,64,...,480; remap directly to these nodes.
    values = blur(vectors*weights[..., None], .7)/(blur(weights, .7)[..., None]+.02)
    y, x = np.indices(left.shape, dtype='f')
    return cv2.remap(values, x/32.-1., y/32.-1., cv2.INTER_LINEAR)


def register(anchor, prior):
    a, b = field(anchor), field(prior)
    forward, back = displacement(a, b), displacement(b, a)
    y, x = np.indices(a.shape, dtype='f')
    reverse = cv2.remap(back, x+forward[..., 0], y+forward[..., 1], cv2.INTER_LINEAR)
    error = np.sum((forward+reverse)**2, axis=-1)
    shift = forward/(1.+error[..., None]/16.)
    aligned = cv2.remap(prior, x+shift[..., 0], y+shift[..., 1],
                        cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return aligned


def supported(anchor, aligned):
    """Retain source color and limit prior detail where boundary signs disagree."""
    a, b = field(anchor), field(aligned)
    corr = blur(a*b, 6.)/np.sqrt(blur(a*a, 6.)*blur(b*b, 6.)+.01)
    y = anchor.astype('f')
    delta = aligned.astype('f')-y
    high = delta-blur(delta, 4.)
    raw = y-blur(y, 4.)
    scale = np.sqrt((blur(np.mean(raw*raw, 2), 5.)+4.)/
                    (blur(np.mean(high*high, 2), 5.)+4.))
    mix = np.clip(scale*.65, .12, .85)*np.clip(corr, 0., 1.)
    return pixels(y+mix[..., None]*high)


def select(clean, bank, detections):
    if (bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8
            or np.shape(detections) != (4,) or not np.isfinite(detections).all()):
        raise ValueError("Expected source, anchor and four verified proposals")
    feat = measured_features([clean, *bank[1:]], np.ones((512, 512), 'f'))
    fit = feat@feat[0]
    sharp = [float(edge_strength(p)) for p in bank]
    eligible = [j for j in range(2, 6)
                if detections[j-2] >= .32 and fit[j] >= .55 and sharp[j] >= sharp[1]]
    distinct = distinct_views(bank, clean)
    ids = []
    for j in sorted(eligible, key=lambda k: -fit[k]):
        if all(distinct(j, k) for k in ids):
            ids.append(j)
    return dict(ids=ids or [1], fit=fit.tolist(), edge=sharp,
                detections=list(detections), rms=float(np.sqrt(
                    np.mean((bank[1].astype('f')[ROI]-clean[ROI])**2))))


def compose(source, clean, anchor, first, second, detect):
    aligned = [register(anchor, pic) for pic in (first, second)]
    bank = np.stack([source, anchor, first, second, *aligned])
    scores = [float(detect(pic)) for pic in bank[2:]]
    meta = select(clean, bank, scores)
    control = np.stack([supported(anchor, p) for p in [first, second, *aligned]]+[anchor])
    return bank, control, meta