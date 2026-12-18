"""Recover screen detail at a locally supported spatial scale."""
import cv2
import numpy as np

import portrait_glare_hypotheses as glare
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_screen_alternatives import REGIONS
from portrait_texture_alignment import descriptors


def bands(anchor, proposal):
    """Offer two detail ranges, using one high-frequency contour at a time."""
    _check(anchor)
    _check(proposal)
    base, draft = [cv2.cvtColor(q, cv2.COLOR_BGR2GRAY).astype('f') for q in (anchor, proposal)]
    y, x = np.indices(base.shape, dtype='f')
    radius = np.hypot((x-256.)/136., (y-283.)/152.)
    w = np.clip((1.05-radius)/.24, 0., 1.)
    w = w*w*(3.-2.*w)
    for scale in (4., 12.):
        a = base-blur(base, scale)
        b = draft-blur(draft, scale)
        gain = np.sqrt((blur(a*a, 15.)+9.)/(blur(b*b, 15.)+9.))
        change = b*np.clip(gain, .5, 1.35)-a
        yield _bytes(anchor.astype('f')+(w*change)[..., None])


def fit(anchor, narrow, wide, observation, *, steps=5):
    """Find how much of the wider band can be used in each facial region.

    Start with the narrow reconstruction. Test local contour agreement against
    the actual capture, then separately validate the complete reconstructed face.
    """
    if type(steps) is not int or not 1 <= steps <= 8:
        raise ValueError("Expected 1 to 8 refinement steps")
    for p in (anchor, narrow, wide, observation):
        _check(p)
    shared = glare.shared
    observed = shared.band(observation, (4., 16.))

    def support(pic):
        return shared.agreement(observed, shared.band(pic, (4., 16.)))

    order = tuple(REGIONS)
    prior = support(anchor)
    initial = support(narrow)
    required = np.array([max(.75, prior[k]-.03, initial[k]-.03) for k in order])
    # Softly partition overlapping eye, mouth and nasal fields.
    y, x = np.indices(observed.shape, dtype='f')
    masks = np.stack([np.exp(-.5*(((x-i)/w)**2+((y-j)/h)**2))
                      for i, j, w, h in REGIONS.values()])
    masks /= np.maximum(masks.sum(0), .20)
    delta = wide.astype('f')-narrow

    def image(u):
        mix = np.sum(masks*np.float32(u)[:, None, None], axis=0)
        return _bytes(narrow.astype('f')+mix[..., None]*delta)

    lo = np.zeros(len(order))
    hi = np.ones(len(order))
    for _ in range(steps):
        trial = (hi+lo)*.5
        scores = support(image(trial))
        good = np.array([scores[k] for k in order]) >= required
        hi = np.where(good, hi, trial)
        lo = np.where(good, trial, lo)
    return image(lo), dict(zip(order, lo.tolist()))


def screen(observation, anchor, decoded, shadow=False):
    """Yield screen hypotheses with diagnostics, including any that failed."""
    render = glare.shadow_render if shadow else glare.decorate
    direct = render(observation, decoded)
    narrow, wide = bands(anchor, decoded)
    adaptive, weights = fit(anchor, narrow, wide, observation)
    initial, _ = glare.score(observation, anchor)
    power = max(1.e-6, float(descriptors(anchor)[4].std()))
    for name, q in (('direct', direct), ('narrow', narrow), ('wide', wide), ('local', adaptive)):
        info, replay = glare.score(observation, q)
        ratio = float(descriptors(q)[4].std())/power
        passed = glare.plausible(info) and info['mean'] >= initial['mean']-.035 and .78 < ratio < 1.32
        yield name, q, replay, info, ratio, bool(passed), weights if name == 'local' else {}
