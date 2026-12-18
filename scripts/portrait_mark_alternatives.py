"""Diagnose isolated marks among equally consistent portrait hypotheses.

Agreement here describes a set of model outputs, not the probability that a
feature existed. Keep the original hypotheses available for comparison.
"""
import cv2
import numpy as np

from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera


def masks(pictures, *, compact=True):
    """Look for local extrema missing even in a local neighborhood of all peers."""
    if (not 3 <= len(pictures) <= 16 or any(not isinstance(p, np.ndarray)
            or p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in pictures)):
        raise ValueError('Expected three to sixteen BGR8 portrait hypotheses')
    gray = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in pictures])
    if type(compact) is not bool:
        raise ValueError('Expected a boolean neighborhood selector')
    diameter = 3 if compact else 7
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    smooth = [cv2.GaussianBlur(p.astype('f'), (7, 7), 1.3) for p in gray]
    low = np.stack([cv2.erode(p, kernel) for p in smooth])
    high = np.stack([cv2.dilate(p, kernel) for p in smooth])
    # For a pixel of the current image, the second most extreme value
    # bounds how far the nearest other draw can be from it.
    floor = np.partition(low, 1, axis=0)[1]
    ceiling = np.partition(high, -2, axis=0)[-2]
    result = []
    for lum in smooth:
        excess = np.maximum(floor-lum, lum-ceiling)
        active = (excess > 12.).astype('uint8')
        active[:136] = active[408:] = 0
        active[:, :136] = active[:, 376:] = 0
        count, labels, stats, _ = cv2.connectedComponentsWithStats(active, 8)
        mask = np.zeros_like(active)
        boxes = []
        for i in range(1, count):
            x, y, w, h, area = map(int, stats[i])
            if min(w, h) < 3 or area < 14:
                continue
            if compact and (max(w, h) > 15 or area < w*h*.40 or min(w, h) < max(w, h)*.5):
                continue
            if not compact and (max(w, h) > 26 or area < w*h*.28):
                continue
            local = np.s_[y:y+h, x:x+w]
            component = labels[local] == i
            peak = float(excess[local][component].max())
            if peak < 24.:
                continue
            mask[local][component] = 1
            boxes.append([x, y, w, h, area, peak])
        result.append((mask, boxes))
    return result


def alternatives(raw, pictures, *, compact=True):
    """Supply a local alternative from the closest peer, without smoothing the whole face."""
    annotations = masks(pictures, compact=compact)
    camera = BlockMeanCamera(16)
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not all(camera.contains(raw, p) for p in pictures)):
        raise ValueError('Inconsistent observation')
    for i, (mask, boxes) in enumerate(annotations):
        original = pictures[i]
        if not boxes:
            yield original, []
            continue
        out = original.copy()
        records = []
        for x, y, w, h, area, peak in boxes:
            region = np.s_[y-8:y+h+8, x-8:x+w+8]
            src = original[region].astype('f')
            m = mask[region].copy()
            local = np.zeros_like(m)
            local[8:8+h, 8:8+w] = m[8:8+h, 8:8+w]
            dist = cv2.distanceTransform(1-local, cv2.DIST_L2, 5)
            edge = (dist > 3) & (dist <= 8) & (m == 0)
            if not edge.any():
                continue
            def cost(j):
                delta = pictures[j][region].astype('f')-src
                return float(np.mean(delta[edge]**2))
            j = min((j for j in range(len(pictures)) if j != i), key=cost)
            alpha = np.clip((6.-dist)/5., 0., 1.)
            alpha = alpha*alpha*(3.-2.*alpha)
            patch = out[region]
            patch[:] = np.rint(patch+(pictures[j][region].astype('f')-patch)*alpha[..., None])
            records.append(dict(box=[x, y, w, h], area=area, peak=peak, peer=j))
        yield project_face(raw, original, out), records
