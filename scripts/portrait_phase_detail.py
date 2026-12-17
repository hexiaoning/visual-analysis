"""Recover locally supported detail while keeping measured colors and facial contours."""
import cv2
import numpy as np

import portrait_shared_appearance as shared
from portrait_screen_alternatives import luminance
from portrait_screen_hypotheses import _check, blur


def condition(raw, hypothesis):
    """Transfer only contrast that agrees at the coarser, observable scale."""
    _check(raw)
    _check(hypothesis)
    source, prior = luminance(raw), luminance(hypothesis)
    result = np.float32(raw)
    y, x = np.indices(source.shape, dtype=np.float32)
    window = np.clip((1.48-np.hypot((x-256)/132., (y-293)/127.))/.45, 0., 1.)
    window = window**2*(3.-2.*window)
    for low, high, strength in ((.55, 1.6, .95), (1.6, 3.5, .85), (3.5, 7., .55)):
        fine = blur(source, low)-blur(source, high)
        detail = blur(prior, low)-blur(prior, high)
        # Compare the phase of the next coarser band. An apparently sharp
        # edge with reversed or unsupported polarity receives no detail.
        a = blur(source, high)-blur(source, high*2.5)
        b = blur(prior, high)-blur(prior, high*2.5)

        def smooth(z):
            return blur(z, max(5., high*1.8))

        aa, bb = smooth(a*a), smooth(b*b)
        support = np.clip(smooth(a*b)/np.sqrt((aa+1.)*(bb+1.)), 0., 1.)
        contrast = np.clip(np.sqrt((aa+4.)/(bb+4.)), .65, 1.6)
        missing = np.clip(1.-np.sqrt((smooth(fine*fine)+.25)/(smooth(detail*detail)+.25)), 0., 1.)
        correction = strength*support*missing*contrast*detail
        result += (window*correction)[..., None]
    return np.uint8(np.clip(np.rint(result), 0., 255.))


def recover(raw, encode, decode):
    """Use the full aligned observation, retaining the original context and chroma."""
    import portrait_generator_shapes as generator

    _check(raw)
    grid = generator.grid((), (0., 0., 0.))
    prior = decode((*encode(raw), grid))
    return refine(raw, prior), prior


def refine(raw, prior):
    """Apply the conservative correction to an already decoded full crop."""
    conditioned = condition(raw, prior)
    y = luminance(raw)
    z = luminance(prior)
    yy, xx = np.indices(y.shape, dtype=np.float32)
    window = np.clip((1.6-np.hypot((xx-256.)/138., (yy-283.)/143.))/.48, 0., 1.)
    window = window*window*(3.-2.*window)
    # A broad correction is safe only where both images agree on edge phase.
    a = blur(y, 2.)-blur(y, 10.)
    b = blur(z, 2.)-blur(z, 10.)
    power = blur(a*a, 8.)
    predicted = blur(b*b, 8.)
    agreement = np.clip(blur(a*b, 8.)/np.sqrt((power+6.)*(predicted+6.)), 0., 1.)
    scale = np.clip(np.sqrt((power+16.)/(predicted+16.)), .6, 1.4)
    mid = scale*(z-blur(z, 5.))-(y-blur(y, 5.))
    # Constrained inverse of a small blur on measured edges, not on model texture.
    estimate = y.copy()
    for _ in range(3):
        residual = y-blur(estimate, 1.8)
        estimate += .9*blur(residual, 1.8)
    restore = np.clip(estimate-y, -18., 18.)
    delta = .48*(luminance(conditioned)-y)+.43*agreement*mid+.72*restore
    result = np.uint8(np.clip(np.rint(np.float32(raw)+(window*delta)[..., None]), 0., 255.))
    return result


def include(raw, rows, pic, infer):
    """Add a supported full-resolution hypothesis, with no loss of count."""
    import portrait_appearance_screen as app

    _check(raw)
    _check(pic)
    if len(rows) > 4 or len({j for j, _, _ in rows}) != len(rows) or any(not 0 <= j < 15 for j, _, _ in rows):
        raise ValueError("Invalid screen hypotheses")
    source = luminance(raw)
    region = np.s_[180:399, 134:376]
    if np.std((source-blur(source, .7))[region]) >= 4.:
        return rows
    s = shared.measure(raw, pic)
    original = float(shared.band(raw, (.65, 2.2))[region].std())
    if (not shared.supported(s) or s['pre_detail'] <= original*1.08
            or s['mean'] < .90 or s['correlation'] < .90):
        return rows
    extra = (20, pic, s)
    poses = app.atlas.difference_test({j: p for j, p, _ in [extra, *rows]}, infer, {})
    rest = [r for r in rows if len(app._visible_subset([extra, r])) == 2 and poses(20, r[0])]
    if len(rest) < len(rows)-1 or len(rest) == 4:
        return rows
    return [extra, *rest]
