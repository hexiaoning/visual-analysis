"""Exposure variants for underexposed, low-contrast eyes on a photographed screen."""
import numpy as np
from portrait_screen_hypotheses import blur, _bytes, _check
from portrait_shared_appearance import luminance


def dark(raw):
    _check(raw)
    y = blur(luminance(raw), 3.)
    eyes = np.concatenate([y[220:262, x-33:x+33] for x in (193, 319)], axis=1)
    return np.median(eyes) < 69 and np.median(y[210:390, 166:346]) < 100


def exposures(raw):
    _check(raw)
    x = blur(np.float32(raw), 2.3)
    y = luminance(x)
    # Blend toward the measured luminance where one channel dominates.
    mid = np.median(x[220:380, 179:333], axis=(0, 1))
    cast = float(np.clip((mid.max()-mid.min()-16.)/48., 0., .8))
    chroma = (x-y[..., None])*(1.-cast)
    low = blur(y, 18.)
    for power, local in ((.53, .22), (.40, .49)):
        target = 255.*(y/255.)**power
        shade = 255.*(low/255.)**power
        yield _bytes((target+local*(137.-shade))[..., None]+chroma)


def generate(raw, encode, decode):
    from portrait_generator_shapes import grid

    neutral = grid((), (0., 0., 0.))
    for i, x in enumerate(exposures(raw)):
        def transform(p):
            return p[:, ::-1].copy() if i else p
        result = decode((*encode(transform(x)), neutral))
        _check(result)
        yield transform(result).copy()
