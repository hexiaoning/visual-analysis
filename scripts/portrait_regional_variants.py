"""Compose local alternatives produced from one aligned photograph.

The enumeration covers a finite product of source-conditioned predictions.
Acceptance measures image structure only, not identity or likelihood.
"""
from itertools import product

import cv2
import numpy as np

from portrait_screen_alternatives import (
    agreement, band, distance, recover, register, supported,
)
from portrait_screen_hypotheses import _bytes, _check, blur, replay


def _weights():
    y, x = np.indices((512, 512), dtype=np.float32)
    def ellipse(cx, cy, rx, ry):
        t = np.clip((1.18 - np.hypot((x-cx)/rx, (y-cy)/ry)) / .45, 0., 1.)
        return t*t*(3.-2.*t)
    # Couple the eyes. Do not combine gaze directions from different views.
    eyes = np.maximum(ellipse(193, 237, 80, 54), ellipse(319, 237, 80, 54))
    nose = ellipse(256, 306, 64, 51)
    mouth = ellipse(256, 378, 96, 52)
    masks = np.stack([eyes, nose, mouth])
    return masks / np.maximum(1., masks.sum(0))


def _valid(stats):
    return (stats['mean'] >= .70 and stats['min'] >= .40
            and .95 <= stats['pre_detail'] <= 7.5)


def _features(image):
    return band(image, (1.4, 7.))


def _detail(y):
    return float(np.std(band(y, (.65, 2.2))[180:399, 134:376]))


def _summary(local, detail):
    return dict(mean=float(np.mean(list(local.values()))), min=min(local.values()),
                pre_detail=detail, local=local)


def _distinct(gaps):
    return max(gaps.values()) >= .18 and np.mean(list(gaps.values())) >= .08


def _patches(views, owner):
    """Keep the reference illumination. Transfer detail with a gradual boundary."""
    masks = _weights()
    base = views[owner].astype(np.float32)
    patches = {}
    for j, pic in views.items():
        delta = pic.astype(np.float32) - base
        relative = delta - blur(delta, 12.)
        for i, mask in enumerate(masks):
            patches[i, j] = relative * mask[..., None]
    return base, patches


def assemble(crop, views):
    """Return actual pixels, quality records and a ledger of suppressed trials.

    A candidate is compared directly against every retained candidate.
    The diversity check is deliberately not treated as transitive.
    """
    _check(crop)
    if not 1 <= len(views) <= 4:
        raise ValueError("Expected one to four generated views")
    observed = band(crop, (4., 16.))
    aligned, records = {}, {}
    for pic in views:
        _check(pic)
    contrast = [float(np.std(_features(pic)[205:394, 155:363])) for pic in views]
    typical = float(np.median(contrast))
    for i, pic in enumerate(views):
        z = register(crop, pic)
        local = agreement(observed, band(z, (4., 16.)))
        rec = _summary(local, _detail(z))
        records[i] = rec
        rec["contrast"] = contrast[i]
        # A clipped presentation or a smoothed face can dominate correlation.
        # Exclude outliers before choosing the face that supplies illumination.
        if _valid(rec) and .72*typical <= contrast[i] <= 1.6*typical:
            aligned[i] = z
    log = dict(views=records, trials=[], rejected=0, suppressed=[])
    if not aligned:
        return [], log
    owner = max(aligned, key=lambda j: records[j]['mean'])
    log['owner'] = owner
    base, patches = _patches(aligned, owner)
    trials = []
    # Use intact predictions as well. These preserve correlated features
    # such as the contour of a pair of glasses spanning the eyes and nose.
    for route in product(aligned, repeat=3):
        a, b, c = (records[k]["local"] for k in route)
        regional = (a["left"], a["right"], b["nose"], c["mouth"])
        score = .65*float(np.mean(regional)) + .35*min(regional)
        # Prefer an intact prediction to a splice when their support is close.
        trials.append((score - .012*(len(set(route))-1), route))
    selected, signatures = [], []
    for score, route in sorted(trials, key=lambda x: -x[0]):
        if len(set(route)) == 1:
            z = aligned[route[0]]
        else:
            z = _bytes(base + sum(patches[k, j] for k, j in enumerate(route)))
        pixels = recover(crop, z)
        signature = _features(pixels)
        coarse = band(pixels, (3.5, 11.))
        for j, (prev, wide) in enumerate(signatures):
            gaps = distance(prev, signature)
            if not _distinct(gaps) or max(distance(wide, coarse).values()) < .11:
                log['suppressed'].append(dict(route=route, against=j, gaps=gaps))
                break
        else:
            local = agreement(observed, band(z, (4., 16.)))
            stats = _summary(local, _detail(z))
            if not _valid(stats):
                log['rejected'] += 1
                continue
            _, evidence = replay(crop, pixels)
            stats.update(evidence)
            if not supported(stats):
                log['rejected'] += 1
                continue
            log['trials'].append(dict(route=route, stats=stats, score=score))
            selected.append((route, pixels, stats))
            signatures.append((signature, coarse))
    return selected, log
