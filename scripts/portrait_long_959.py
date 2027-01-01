"""Single-image exposure hypotheses with cross-scale alias rejection."""
import cv2
import numpy as np

from portrait_angular_953 import restore_midpoint
from portrait_branches import measured_features
from portrait_equal_exposure import _offset
from portrait_ghost_958 import displacement, split, distinct_pair
from portrait_guided_phase import edge_strength
from portrait_screen_951 import prepare
from portrait_screen_hypotheses import _check


def consistent(peaks):
    """Opposite directions represent the same unordered pair."""
    p = np.asarray(peaks, dtype=float)
    if p.shape != (3, 3) or not np.isfinite(p).all():
        raise ValueError("Expected three finite correlation peaks")
    v = p[:, :2]
    radius = np.linalg.norm(v[0])
    d = np.minimum(np.linalg.norm(v-v[0], axis=1), np.linalg.norm(v+v[0], axis=1))
    return bool(radius >= 10. and p[0, 2] >= .10 and p[1:, 2].min() >= .055
                and d.max() <= max(2., .12*radius))


def peak_gate(peaks, removed):
    """Only veto inconsistent directions when spectral peaks have measurable energy."""
    stable = consistent(peaks)
    if not np.isfinite(removed) or removed < 0:
        raise ValueError("Expected nonnegative spectral residual")
    return bool(peaks[0][2] >= .10 and (removed < .5 or stable))


def candidates(raw):
    _check(raw)
    center, motion, error = restore_midpoint(raw)
    clean, info = prepare(raw)
    smooth = cv2.GaussianBlur(raw, (0, 0), 1.6)
    peaks = [_offset(x) for x in (raw, clean, smooth)]
    dx, dy, strength = peaks[0]
    images = [raw, center]
    if strength >= .10:
        flow = displacement(raw, dx, dy)
        images.extend(split(raw, flow))
        images.extend(split(center, flow))
    else:
        images.extend([raw, raw, center, center])
    pics = np.stack(images)
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    fit = feat@feat[0]
    edges = [float(edge_strength(q)) for q in pics]
    ids = [1]
    pairs = []
    for j in (4, 2):
        if strength >= .10 and distinct_pair(pics[1 if j == 4 else 0], *pics[j:j+2]):
            pairs.append(j)
    if peak_gate(peaks, info["removed"]):
        from portrait_shutter_detail import different
        for j in pairs:
            for k in (j, j+1):
                if fit[k] >= .55 and edges[k] >= .90*edges[1] and all(
                        different(pics[k], pics[h]) and different(pics[h], pics[k]) for h in ids):
                    ids.append(k)
            if len(ids) > 1:
                break
    return pics, dict(ids=ids, peaks=peaks, fit=fit.tolist(), edge=edges, pairs=pairs,
                      stable=consistent(peaks), rms=float(error), screen=info)