"""One observed-detail estimate per face, selected from the source spectrum alone.

Thresholds are empirical for aligned 512 px crops. All strengths share the
same 8-bit light scale. Varying sharpness never constitutes an extra face.
"""
import cv2
import numpy as np

import portrait_shared_appearance as shared
from portrait_screen_alternatives import luminance
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_spectral_source import periodic


def steepen(y, scale):
    """Steepen edges along the normal with a bounded curvature displacement."""
    p = blur(y, scale)
    dx = cv2.Sobel(p, -1, 1, 0, scale=.125)
    dy = cv2.Sobel(p, -1, 0, 1, scale=.125)
    grad = dx*dx + dy*dy
    xx = cv2.Sobel(p, -1, 2, 0, scale=.25)
    yy = cv2.Sobel(p, -1, 0, 2, scale=.25)
    xy = cv2.Sobel(p, -1, 1, 1, scale=.25)
    curve = (dx*dx*xx + dy*dy*yy + 2*dx*dy*xy)/(grad+.15)
    support = grad/(blur(grad, scale*2.)+.40)
    g = np.sqrt(grad)
    delta = -scale*.72*np.tanh(curve*scale*3./(g+.4))*np.minimum(support, 1.)
    return np.clip(g*delta, -22., 22.)


def revise(raw, base):
    """Propose a single alternative to the existing filtered estimate."""
    _check(raw)
    _check(base)
    y = luminance(raw)
    g = luminance(base)

    def strength(a):
        return float(np.std(a[174:408, 130:380]))

    def apply(delta):
        return _bytes(base.astype(np.float32) + delta[..., None])

    def focus(width, mid_gain, fine_gain):
        z = periodic(y)
        v = blur(z, width)
        response = v + mid_gain*(v-blur(z, 4.6)) + fine_gain*(v-blur(v, 1.88))
        return _bytes(blur(tint, 2.35) + response[..., None])

    grain = strength(y-blur(y, .65))
    if grain > 5.:
        # The observation is still usable for alignment and generative proposals.
        return 'grid', None

    detail = strength(blur(g, .65)-blur(g, 2.2))
    if detail > 7.5:
        # Excess fine energy can come from patterned fabric across the face.
        coarse = blur(g, 2.5)
        for k in (.40, .55, .70, .85, 1.):
            reduced = apply(k*(coarse-g))
            if shared.supported(shared.measure(raw, reduced)):
                return 'weave', reduced
        return 'source', base

    tint = raw.astype(np.float32) - y[..., None]
    b = blur(y, 3.2)
    mid = strength(blur(y, 1.55)-b)
    contrast = strength(y)
    if detail < 1.25:
        if mid > 1.25*detail and grain < .6:
            return 'deblur', focus(1.32, 1.83, .41)
        if contrast < 20.:
            return 'low', apply(.4*steepen(g, 1.88)+.18*(g-blur(g, 7.)))
        return 'source', base

    if contrast < 30. and .75 < grain < 1.25 and mid > 3.5:
        return 'moderate', focus(1.1, .8, -.35)
    if grain > 1.25:
        broad = strength(b-blur(y, 6.5))
        if broad > 7. and grain < 2.:
            v = blur(g, 2.4)
            return 'ink', apply(.42*(g-v)+.53*(v-blur(g, 7.))+.63*steepen(g, 1.88))
        if mid < .64*broad:
            return 'soften', apply(-.58*(g-blur(g, 2.4)))
    if grain < .4 and contrast > 40. and strength(blur(tint, 3.)-blur(tint, 13.)) < 3.:
        return 'natural', focus(.62, .18, -.35)
    return 'source', base


def select_source(raw, base, usable):
    """Return at most one vetted source hypothesis, even if several filters fit."""
    mode, revised = revise(raw, base)
    if revised is not None and mode != 'source':
        stats = shared.measure(raw, revised)
        if shared.supported(stats):
            return revised, stats
    if usable:
        stats = shared.measure(raw, base)
        if shared.supported(stats):
            return base, stats
    return None
