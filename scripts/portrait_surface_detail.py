"""Vary lower-face dark detail without changing the lip outline or block colors."""

import cv2
import numpy as np

from portrait_lower_face import lower_face_support
from portrait_neutral_preimage import symmetric_neutral_offset
from portrait_part_composition import disjoint_part_masks


def lower_surface_support(points, shape):
    """Find separate upper-lip, chin and cheek supports inside the measured face."""
    marks = np.asarray(points, dtype=np.float64)
    region = lower_face_support(marks, shape)
    left, right = marks[76], marks[82]
    axis = right - left
    width = np.linalg.norm(axis)
    if width < 1.:
        raise ValueError("Mouth corners must define a face axis")
    across = axis / width
    down = np.array([-across[1], across[0]])
    center = (left + right) / 2
    chin = float(np.clip((marks[16] - center) @ down / width, .36, 1.35))
    y, x = np.indices(shape, dtype=np.float32)
    u = ((x - center[0]) * across[0] + (y - center[1]) * across[1]) / width
    v = ((x - center[0]) * down[0] + (y - center[1]) * down[1]) / width

    def smooth(t):
        t = np.clip(t, 0., 1.)
        return (t * t * (3. - 2. * t)).astype(np.float32)

    face = np.zeros(shape, dtype=np.uint8)
    lip = np.ones(shape, dtype=np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(np.rint(marks[:33]).astype(np.int32)), 1)
    cv2.fillConvexPoly(lip, cv2.convexHull(np.rint(marks[76:88]).astype(np.int32)), 0)
    inner_face = cv2.distanceTransform(face, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    from_lip = cv2.distanceTransform(lip, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    safe = region * smooth(inner_face / max(2., .10 * width)) * smooth((from_lip - 1.) / max(1., .055 * width))

    above = np.hypot(u / .70, (v + .18) / .37)
    below = np.hypot(u / .75, (v - .61 * chin) / (.63 * chin))
    side = np.hypot((np.abs(u) - .9) / .58, (v - .26 * chin) / (.9 * chin))
    masks = np.stack([safe * smooth((1. - radius) / .42) for radius in (above, below, side)])
    return disjoint_part_masks(masks, feather=max(1., .04 * width))


def surface_detail_renderer(camera, anchor, points, *, strength=1.6, limit=44, smoothing=0):
    """Build a renderer for independent signed amounts of lower-face dark detail."""
    anchor = np.asarray(anchor)
    if (anchor.dtype != np.uint8 or anchor.ndim != 3 or anchor.shape[-1] != 3 or not anchor.size
            or not np.isfinite(strength) or strength <= 0.):
        raise ValueError("Expected a nonempty BGR8 anchor and a positive detail strength")
    points = np.asarray(points, dtype=np.float64)
    masks = lower_surface_support(points, anchor.shape[:2])
    gray = cv2.cvtColor(anchor.astype(np.float32), cv2.COLOR_BGR2GRAY)
    clear = cv2.GaussianBlur(gray, (0, 0), .75)
    radius = max(1, round(.055 * np.linalg.norm(points[76] - points[82])))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    dark_detail = cv2.morphologyEx(clear, cv2.MORPH_BLACKHAT, brush)
    fields = np.stack([symmetric_neutral_offset(camera, anchor, -strength * dark_detail, mask,
                                               limit=limit, smoothing=smoothing)
                       for mask in masks])

    def render(amounts):
        levels = np.asarray(amounts)
        if levels.shape != (3,) or not np.isin(levels, [-1, 0, 1]).all():
            raise ValueError("Expected three signed detail levels drawn from -1, 0 and 1")
        offset = np.einsum("k,khw->hw", levels.astype(np.int16), fields)
        return (anchor.astype(np.int16) + offset[..., None]).astype(np.uint8)

    return render, masks
