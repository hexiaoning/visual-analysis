"""Fit a sparse exposure trajectory outside the eyes, then test eye replay."""
import cv2
import numpy as np

from portrait_curve_warp_1006 import warp
from portrait_retain_anchor import distinct_views
from portrait_guided_phase import edge_strength


def band(im):
    if im.shape != (512, 512, 3) or im.dtype != np.uint8:
        raise ValueError('Expected 512px BGR bytes')
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype('f')
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(gray, (0, 0), .75)-cv2.GaussianBlur(gray, (0, 0), 3.5)


def fit(observation, candidate):
    a, b = band(observation), band(candidate)
    # Leave a gap to avoid direct filter support across the validation band.
    mask = np.zeros((128, 128), 'f')
    mask[16:35, 20:108] = 1
    mask[81:112, 20:108] = 1
    hold = np.s_[48:68, 24:104]
    padded = cv2.copyMakeBorder(b, 16, 16, 16, 16, cv2.BORDER_REFLECT_101)
    norm = np.sqrt(np.maximum(cv2.matchTemplate(padded*padded, mask, cv2.TM_CCORR), 1.))
    norm += .04*norm.mean()
    residual = mask*a
    layers, shifts, weights = [], [], []
    for _ in range(8):
        corr = cv2.matchTemplate(padded, residual, cv2.TM_CCORR)/norm
        y, x = np.unravel_index(corr.argmax(), corr.shape)
        if corr[y, x] <= 0:
            break
        w = .52*corr[y, x]/norm[y, x]
        piece = padded[y:y+128, x:x+128]
        residual -= w*piece*mask
        layers.append(piece)
        shifts.append((4*(16-int(x)), 4*(16-int(y))))
        weights.append(float(w))

    def similarity(p, q):
        return float((p*q).sum()/np.sqrt((p*p).sum()*(q*q).sum()+1.))

    pred = sum((v*w for v, w in zip(layers, weights)), np.zeros_like(a))
    return dict(path=shifts, weights=weights, eye=similarity(pred[hold], a[hold]),
                direct=similarity(b[hold], a[hold]), train=similarity(pred*mask, a*mask))


def unique_sources(ids):
    """A WFLW warp of an existing proposal is not a new appearance."""
    ids = list(ids)
    if ids == [1]:
        return [1]
    kept = []
    for j in ids:
        if j not in (2, 3, 4, 5):
            raise ValueError('Expected two priors and their warps')
        if all(j % 2 != k % 2 for k in kept):
            kept.append(j)
    return kept


def candidates(clean, anchor, bank, pts, target, detect):
    priors = [bank[2], bank[3], *[warp(bank[j], pts[j], target) for j in (2, 3)]]
    return rank(clean, bank[0], anchor, priors, detect), priors


def rank(clean, raw, anchor, priors, detect):
    pics = np.stack([raw, anchor, *priors])
    records = [fit(clean, p) for p in pics]
    strength = [float(edge_strength(p)) for p in pics]
    detections = [float(detect(p)) for p in priors]
    distinct = distinct_views(pics, clean)
    chosen = []
    for j in sorted(range(2, 6), key=lambda i: -records[i]['eye']):
        if (detections[j-2] >= .32 and records[j]['eye'] >= .55
                and records[j]['train'] >= .55 and strength[j] >= strength[1]
                and all(distinct(j, k) for k in chosen)):
            chosen.append(j)
    return dict(ids=unique_sources(chosen) or [1], fit=[v['eye'] for v in records], edge=strength,
                detections=detections, replay=records)