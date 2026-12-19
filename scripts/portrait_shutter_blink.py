"""Offline blink hypotheses on aligned, full-resolution exposures.

This research module never receives a sharp reference. The support checks
only determine compatibility, not whether the person actually blinked.
"""
import cv2
import numpy as np

import portrait_eyelid_support as lids
import portrait_glare_hypotheses as glare
import portrait_opening as opening
import portrait_shape_statistics as shape
from portrait_screen_hypotheses import _check
from portrait_shutter_detail import different


def lid_evidence(image, points):
    """Measure darkness relative to skin on both sides of each predicted lid."""
    _check(image)
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (98, 2) or not np.isfinite(p).all():
        raise ValueError("Expected 98 finite WFLW points")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    result = []
    for start in (60, 68):
        eye = p[start:start+8]
        center, u, v, scale = lids._axes(eye)
        x = np.linspace(-23., 23., 33, dtype=np.float32)
        top, bottom = lids._bounds(eye, center, u, v, scale, x)
        mid = (top+bottom)*.5
        ys = np.arange(-12, 13, dtype=np.float32)[:, None]+mid
        xy = center+scale*(u*x[:, None]+v*ys[..., None])
        if xy.min() < 0 or xy.max() > 511:
            raise lids.UnsupportedGeometry("Eye outside image")
        values = cv2.remap(gray, xy, None, cv2.INTER_LINEAR)
        # Sample along the estimated lash curve. A broad featureless dark
        # area has little contrast against at least one of the two sides.
        skin = np.minimum(values[:5].mean(0), values[-5:].mean(0))
        contrast = skin-values[8:17].min(0)
        result.append(dict(coverage=float((contrast >= 9.).mean()),
                           contrast=float(np.median(contrast)),
                           black=float((values <= 3.).mean())))
    return result


def closed_state(heights, evidence):
    """Require agreement across both HR-noSA crops and both eyelids."""
    if heights is None:
        return False
    h = np.asarray(heights)
    if h.shape != (2, 3) or not np.isfinite(h).all() or len(evidence) != 2:
        raise ValueError("Expected two crop measurements and two eye records")
    return bool(h[:, :2].min() >= 0. and h[:, :2].max() <= 5.5 and
                all(row["coverage"] >= .55 and row["contrast"] >= 10.
                    and row["black"] <= .08 for row in evidence))


def propose(raw, parent, infer):
    """Return a diagnostic draft with its eligibility, never auto-accept it."""
    _check(raw)
    _check(parent)
    p = shape.locate(parent, infer)
    draft = lids.closed_draft(parent, p)
    # Retain the parent's low-frequency shading across both eye sockets.
    change = draft.astype(np.float32)-parent
    correction = cv2.GaussianBlur(change, (0, 0), 6.)
    draft = np.clip(np.rint(draft-.75*correction), 0, 255).astype(np.uint8)
    score, _ = glare.score(raw, draft)
    heights = opening.measure(draft, infer)
    evidence = lid_evidence(draft, shape.locate(draft, infer))
    state = closed_state(heights, evidence)
    distinct = bool(different(parent, draft) and different(draft, parent))
    supported = (score["mean"] >= .85 and score["low"] >= .75 and
                 score["correlation"] >= .90 and 1. <= score["detail"] <= 7.5)
    return draft, dict(score=score, eyes=evidence, closed=state, supported=supported,
                       distinct=distinct, eligible=state and supported and distinct,
                       heights=None if heights is None else heights.tolist())


def carry_detail(guide, generated):
    """Restore the exposure guide's colour and broad lighting to a sharp draft."""
    _check(guide)
    _check(generated)
    base = guide.astype(np.float32)
    target = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    source = cv2.cvtColor(generated.astype(np.float32), cv2.COLOR_BGR2GRAY)
    # Only carry luminance detail. A local contrast estimate prevents a
    # low-contrast decoded face from imposing a washed-out lighting model.
    def smooth(y, sigma):
        return cv2.GaussianBlur(y, (0, 0), sigma)
    def energy(y):
        mid = smooth(y, 2.)-smooth(y, 10.)
        return np.sqrt(smooth(mid*mid, 9.)+9.)
    ratio = np.clip(energy(target)/energy(source), .65, 1.4)
    detail = ratio*(source-smooth(source, 5.))
    delta = detail-(target-smooth(target, 5.))
    return np.clip(np.rint(base+delta[..., None]), 0, 255).astype(np.uint8)
