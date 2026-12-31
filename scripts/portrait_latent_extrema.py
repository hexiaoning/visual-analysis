"""Sample opposite local contrast hypotheses before portrait synthesis."""
import cv2
import numpy as np


def split_exposure(image, radius=9):
    """Return opposite contrast allocations averaging exactly to the observation."""
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8
            or type(radius) is not int or not 1 <= radius <= 32):
        raise ValueError("Expected aligned 512px BGR8 and radius in 1..32")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    smooth = cv2.GaussianBlur(gray, (0, 0), 2.)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    contrast = .5*(cv2.dilate(smooth, kernel)-cv2.erode(smooth, kernel))
    # Remove broad shading to concentrate the perturbation on feature widths.
    detail = contrast-cv2.GaussianBlur(contrast, (0, 0), 1.7*radius)
    y, x = np.indices(gray.shape)
    mask = np.clip((1.2-np.hypot((x-256)/155, (y-271)/154))/.4, 0., 1.)
    raw = image.astype(np.int16)
    capacity = np.minimum(raw, 255-raw)
    delta = np.rint(1.65*mask*detail).astype(np.int16)[..., None]
    delta = np.clip(delta, -capacity, capacity)
    return (raw+delta).astype('uint8'), (raw-delta).astype('uint8')


def steer(center, left, right, gain):
    """Perturb style and intermediate modulation while retaining fine texture."""
    if (not len(center) == len(left) == len(right) == 15 or
            not np.isfinite(gain) or abs(gain) > 4):
        raise ValueError("Invalid GFPGAN encoding or perturbation")
    return tuple(c + (.5*gain)*(a-b) for c, a, b in zip(center[:11], left, right)) + center[11:]


def balance(image, first, second, sigma=2.):
    """Correct the *pair average* while keeping the generated half-difference.

    Match low frequencies of the input by adding a common residual, then
    bound the symmetric component to available headroom in each channel.
    A zero sigma requests exact linear BGR replay, including the input noise.
    """
    if (any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (image, first, second))
            or not np.isfinite(sigma) or not 0 <= sigma <= 32):
        raise ValueError("Expected aligned BGR8 images and a finite blur radius")
    center = .5*(first.astype('f')+second)
    delta = .5*(first.astype('f')-second)
    if sigma:
        center += cv2.GaussianBlur(image-center, (0, 0), sigma)
    else:
        center = image
    center = np.rint(center).clip(0, 255).astype(np.int16)
    cap = np.minimum(center, 255-center)
    delta = np.clip(np.rint(delta).astype(np.int16), -cap, cap)
    return (center+delta).astype('uint8'), (center-delta).astype('uint8')


def select_pair(fit, stable, drift, energy, distinct, limit=.2):
    """Retain two clear alternatives only if distinct before and after correction.

    Layout: input, central rendering, then four pairs (unmodified first).
    Require a common observation model for both signs. Do not allow a change
    of noise level alone to convert duplicates into distinct hypotheses.
    """
    table = np.asarray([fit, stable, drift, energy], dtype=float)
    if (table.shape != (4, 10) or not np.isfinite(table).all() or (table < 0).any()
            or not np.isfinite(limit) or not 0 <= limit <= 1 or len(distinct) != 4):
        raise ValueError("Expected ten nonnegative scores per row and four flags")
    fit, stable, drift, energy = table
    def eligible(j):
        original = 1 if j == 1 else 2+j % 2
        return (fit[j] >= .75 and drift[j] <= limit and energy[original] > 0
                and .8 <= energy[j]/energy[original] <= 1.25)
    valid = [j for j in range(1, 10) if eligible(j)]
    pairs = [(j, j+1) for i, j in enumerate((2, 4, 6, 8))
             if distinct[0] and distinct[i] and j in valid and j+1 in valid]
    def value(j):
        return stable[j] - .15*drift[j]
    if pairs:
        return list(max(pairs, key=lambda pair: min(map(value, pair))))
    return sorted(valid, key=value, reverse=True)[:1]
