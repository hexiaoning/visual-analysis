"""Fit and feather a photographic part without deforming its landmark shape."""

import cv2
import numpy as np


def part_similarity(source, target):
    """Fit bounded scale, roll and translation from corresponding local points."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if (source.ndim != 2 or source.shape != target.shape or source.shape[1] != 2
            or len(source) < 2 or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError('Expected matching finite xy landmarks for one facial part')
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    p, q = source-source_center, target-target_center
    spread = np.square(p).sum()
    if spread <= 1.e-6 or np.square(q).sum() <= 1.e-6:
        raise ValueError('Local landmarks must have distinct coordinates')
    dot = np.sum(p*q)
    cross = np.sum(p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0])
    scale = np.clip(np.hypot(dot, cross)/spread, .70, 1.42)
    turn = np.clip(np.arctan2(cross, dot), -np.pi/9, np.pi/9)
    cosine, sine = np.cos(turn)*scale, np.sin(turn)*scale
    linear = np.array([[cosine, -sine], [sine, cosine]])
    return np.column_stack((linear, target_center-linear@source_center))


def feathered_part_transfer(anchor, donor, mask, transform, *, sigma=13., detail_only=False):
    """Blend an aligned region, adapting its illumination from the transition band."""
    anchor, donor = np.asarray(anchor), np.asarray(donor)
    weight = np.asarray(mask, dtype=np.float32)
    transform = np.asarray(transform, dtype=np.float64)
    if (anchor.ndim != 3 or anchor.shape[2] != 3 or anchor.shape != donor.shape or not anchor.size
            or anchor.dtype != np.uint8 or donor.dtype != np.uint8 or weight.shape != anchor.shape[:2]
            or not np.isfinite(weight).all() or weight.min() < 0 or weight.max() > 1
            or transform.shape != (2, 3) or not np.isfinite(transform).all()
            or not np.isfinite(sigma) or sigma <= 0):
        raise ValueError('Expected matching BGR8 images, a unit mask, and a finite affine transform')
    support = weight > 0.
    out = anchor.copy()
    if not support.any():
        return out
    ys, xs = np.where(support)
    # The extra context keeps low-frequency estimates independent of the feather edge.
    reach = int(np.ceil(3*sigma))
    y0, y1 = max(0, ys.min()-reach), min(anchor.shape[0], ys.max()+reach+1)
    x0, x1 = max(0, xs.min()-reach), min(anchor.shape[1], xs.max()+reach+1)
    section = np.s_[y0:y1, x0:x1]
    local_transform = transform.copy()
    local_transform[:, 2] -= (x0, y0)
    current = anchor[section].astype(np.float32)
    moved = cv2.warpAffine(donor, local_transform, (x1-x0, y1-y0), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    alpha = np.minimum(1., weight[section]/.75)
    alpha = alpha*alpha*(3.-2.*alpha)
    delta = current-moved
    if detail_only:
        adapted = moved+cv2.GaussianBlur(delta, (0, 0), sigma)
    else:
        transition = alpha*(1.-alpha)
        if not transition.any():
            covered = (alpha > 0.).astype(np.uint8)
            interior = cv2.erode(covered, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            transition = (covered-interior).astype(np.float32)
        mass = cv2.GaussianBlur(transition, (0, 0), sigma)
        local = cv2.GaussianBlur(delta*transition[..., None], (0, 0), sigma)
        # Where the visible ring is weak, use a broader average of the same ring.
        average = (delta*transition[..., None]).sum(axis=(0, 1)) / max(1.e-5, float(transition.sum()))
        light = (local+.002*average)/(mass[..., None]+.002)
        adapted = moved+np.clip(light, -64., 64.)
    mixed = current+(adapted-current)*alpha[..., None]
    out[section] = np.clip(np.floor(mixed+.5), 0, 255).astype(np.uint8)
    return out
