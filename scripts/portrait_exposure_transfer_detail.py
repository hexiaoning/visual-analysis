"""Use aligned short-exposure estimates as structural guides for a sharp face prior."""
import numpy as np

import portrait_exposure_states as states
import portrait_shared_appearance as shared
from portrait_screen_hypotheses import _bytes, _check, blur


def transfer(state, prior):
    """Match contrast at measured scales before transferring fine texture."""
    _check(state)
    _check(prior)
    aligned = shared.register(state, prior)
    x = shared.luminance(state)
    y = shared.luminance(aligned)
    a = blur(x, 2.)-blur(x, 9.)
    b = blur(y, 2.)-blur(y, 9.)
    aa, bb, ab = (blur(v, 7.) for v in (a*a, b*b, a*b))
    agree = np.clip(ab/np.sqrt((aa+2.)*(bb+2.)), 0., 1.)
    contrast = np.clip(np.sqrt((aa+12.)/(bb+12.)), .7, 1.4)
    # High-frequency content can be missing due to exposure. Retain measured
    # texture where it has comparable energy and the same coarse polarity.
    xf = x-blur(x, 2.4)
    yf = y-blur(y, 2.4)
    amount = np.clip(1.-np.sqrt((blur(xf*xf, 6.)+1.)/(blur(yf*yf, 6.)+1.)), 0., 1.)
    strength = (.22+.72*amount)*(.45+.55*agree)
    middle = (blur(y, 2.4)-blur(y, 5.5))*contrast-(blur(x, 2.4)-blur(x, 5.5))
    band = strength*(1.16*contrast*yf-xf)+(.04+.44*agree)*middle
    yy, xx = np.indices(x.shape, dtype=np.float32)
    mask = np.clip((1.57-np.hypot((xx-256.)/139., (yy-295.)/135.))/.45, 0., 1.)
    return _bytes(state.astype(np.float32)+(mask*mask*(3.-2.*mask)*band)[..., None])


def propose(raw, residual, encode, decode):
    from portrait_generator_shapes import grid

    neutral = grid((), (0., 0., 0.))
    center = next(states.render(raw, residual, 1., 0.))
    prior = decode((*encode(center), neutral))
    return [transfer(p, prior) for p in states.render(raw, residual, 1.28, 1.5)]
