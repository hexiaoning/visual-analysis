"""Cross-validated support for two separately moving appearances."""
import cv2
import numpy as np
from portrait_echo_1008 import band, fit


def split_replay(observed, candidate, hold):
    """Recover nonnegative shutter weights without using the held-out strip."""
    a, b = band(observed), band(candidate)
    mask = np.zeros_like(a)
    mask[16:112, 20:108] = 1
    lo, hi = hold
    mask[lo-12:hi+12] = 0
    padded = cv2.copyMakeBorder(b, 16, 16, 16, 16, cv2.BORDER_REFLECT_101)
    norm = np.sqrt(np.maximum(cv2.matchTemplate(padded*padded, mask, cv2.TM_CCORR), 1.))
    norm += .04*norm.mean()
    pred = np.zeros_like(a)
    for _ in range(8):
        score = cv2.matchTemplate(padded, (a-pred)*mask, cv2.TM_CCORR)/norm
        y, x = np.unravel_index(score.argmax(), score.shape)
        weight = .52*score[y, x]/norm[y, x]
        if weight <= 0:
            break
        pred += weight*padded[y:y+128, x:x+128]
    return pred[lo:hi, 24:104].ravel().astype(float)


def evidence(observed, candidates):
    strips = [(46, 68), (82, 104)]
    target = band(observed)
    y = np.concatenate([target[a:b, 24:104].ravel() for a, b in strips]).astype(float)
    pred = np.stack([np.concatenate([split_replay(observed, pic, s) for s in strips])
                     for pic in candidates])
    return y, pred


def benefit(y, pred, i, j):
    """Equal contribution, compared to both constituents and the best single."""
    if i == j or not 0 <= i < len(pred) or not 0 <= j < len(pred):
        raise ValueError("expected two different members")
    if not np.isfinite(pred).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite evidence")
    def score(x):
        return (x@y)/np.sqrt((x*x).sum(-1)*(y@y)+1.)
    scores = score(pred)
    mix = float(score((pred[i]+pred[j])*.5))
    return float(mix-max(scores[i], scores[j])), float(mix-scores.max())


def midpoint_gain(observed, candidates, i, j):
    def score(x):
        z = fit(observed, x)
        return z['eye']+z['train']
    singles = [score(x) for x in candidates]
    mid = cv2.addWeighted(candidates[i], .5, candidates[j], .5, 0.)
    value = score(mid)
    return value-max(singles[i], singles[j]), value-max(singles)


def pair_support(observed, candidates, i, j):
    """Local replay plus evidence of resolved edges in both views."""
    from portrait_guided_phase import edge_strength
    if i == j or not 0 <= i < len(candidates) or not 0 <= j < len(candidates):
        raise ValueError("expected two different members")
    selected = [candidates[i], candidates[j]]
    target, predicted = evidence(observed, selected)
    gain = benefit(target, predicted, 0, 1)[0]
    edge = min(map(edge_strength, selected))-edge_strength(observed)
    return dict(gain=gain, edge=float(edge), supported=bool(gain > 0 and edge > 0))