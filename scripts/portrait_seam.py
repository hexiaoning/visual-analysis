"""Select local portrait ownership where mixing would duplicate contours."""

from numbers import Integral

import cv2
import numpy as np

from portrait_codebook_coherence import integer_min_cut


def transition_risk(anchor, source, *, opencl=False):
    """Price seams through inconsistent color or strong edges in either source."""
    anchor, source = np.asarray(anchor), np.asarray(source)
    if (anchor.ndim != 3 or not all(anchor.shape[:2]) or anchor.shape[2] != 3
            or anchor.dtype != np.uint8 or anchor.shape != source.shape or source.dtype != np.uint8):
        raise ValueError("Expected matching nonempty BGR8 images")

    def gradients(image):
        frame = cv2.UMat(image) if opencl else image
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        if opencl:
            dx, dy = dx.get(), dy.get()
        return np.stack((dx, dy), axis=-1)

    a, b = gradients(anchor), gradients(source)
    color = np.abs(anchor.astype(np.float32) - source).mean(axis=2) / 255.
    strength = np.maximum(np.abs(a), np.abs(b)).sum(axis=2) / 1020.
    difference = np.abs(a-b).sum(axis=2) / 1020.
    return 1. + 6. * color + 4. * strength + 3. * difference


def _binary_seam(weight, risk):
    inside = weight >= .80
    free = (weight > .20) & ~inside
    index = np.full(weight.shape, -1, dtype=np.intp)
    index[free] = np.arange(int(free.sum()))
    maximum = float(risk.max())
    scale = 256. / max(1., maximum / 64.)
    if maximum > 64.:
        risk = risk.astype(np.float64)
    unary = np.rint((2.5 * scale) * (weight[free] - .5)).astype(np.int64)
    links = []
    for left, right in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        a, b = index[left], index[right]
        true_a, true_b = inside[left], inside[right]
        price = np.rint(scale * (risk[left] + risk[right]) * .5).astype(np.int64)
        paired = (a >= 0) & (b >= 0)
        links.extend(zip(a[paired], b[paired], price[paired], strict=True))
        for sites, fixed, donor in ((a, b, true_b), (b, a, true_a)):
            border = (sites >= 0) & (fixed < 0)
            np.add.at(unary, sites[border], np.where(donor[border], price[border], -price[border]))
    inside[free] = integer_min_cut(unary, links)
    return inside


def _narrow_blend(labels, support, core, feather):
    outside = ~labels
    inner_distance = cv2.distanceTransform(labels.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outer_distance = cv2.distanceTransform(outside.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    weight = np.clip(.5 + (inner_distance - outer_distance) / (2. * feather), 0., 1.)
    weight[~support] = 0.
    weight[core] = 1.
    return weight


def content_seam_masks(mask, risk, *, cell=8, feather=3.):
    """Return a minimum-cost seam and an equal-area contour before narrow blending."""
    weight, risk = np.asarray(mask, dtype=np.float32), np.asarray(risk, dtype=np.float32)
    if (weight.ndim != 2 or not all(weight.shape) or risk.shape != weight.shape
            or not np.isfinite(weight).all() or weight.min() < 0. or weight.max() > 1.
            or not np.isfinite(risk).all() or risk.min() < 0.
            or isinstance(cell, (bool, np.bool_)) or not isinstance(cell, Integral) or cell < 1
            or not np.isfinite(feather) or feather <= 0.):
        raise ValueError("Expected unit weights, nonnegative finite risks, and valid seam scale")
    support, core = weight > 0., weight >= .80
    if not support.any():
        return weight.copy(), weight.copy()

    x, y, w, h = cv2.boundingRect(support.astype(np.uint8))
    patch = np.s_[y:y+h, x:x+w]
    size = ((w + cell - 1) // cell, (h + cell - 1) // cell)
    coarse = cv2.resize(weight[patch], size, interpolation=cv2.INTER_AREA)
    costs = cv2.resize(risk[patch], size, interpolation=cv2.INTER_AREA)
    cut = _binary_seam(coarse, costs)
    labels = np.zeros_like(support)
    labels[patch] = cv2.resize(cut.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) >= .5
    labels = (labels & support) | core

    free = np.flatnonzero(support & ~core)
    ranked = free[np.argsort(-weight.ravel()[free], kind="stable")]
    contour = core.copy()
    contour.flat[ranked[:int((labels & ~core).sum())]] = True
    return tuple(_narrow_blend(q, support, core, feather) for q in (labels, contour))
