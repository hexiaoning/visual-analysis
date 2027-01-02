"""Select dissimilar exposure paths before decoding their facial detail."""
import cv2
import numpy as np
from portrait_temporal_split_1083 import select, expand, warp
from portrait_discrete_exposure_1073 import estimate
from portrait_band_reliability_1075 import render


def paths(library, trace, base):
    """Keep plausible replays, maximize local displacement after removing drift."""
    if not np.isfinite(base) or base < 0 or not trace:
        raise ValueError("invalid replay scores")
    seen, pool = set(), []
    for cost, idx, sign in sorted(trace):
        if idx in seen or cost > base*1.01:
            continue
        seen.add(idx)
        v = expand(library[idx], 64)[24:50, 16:48]*sign
        v -= v.mean(axis=(0, 1))
        if np.sqrt(np.mean(v*v)) > .25:
            pool.append((cost, idx, sign, v))
    if not pool:
        return [(0., -1, 0.)]*2
    first = pool[0]
    def quality(row):
        dist = np.sqrt(np.mean((row[3]-first[3])**2))
        return dist/(1.+20.*(row[0]-first[0])/max(base, .01))
    other = [(cost, idx, s*k, v*k) for cost, idx, s, v in pool[1:] for k in (-1., 1.)]
    if not other:
        return [first[:3], (first[0], first[1], -first[2])]
    return [first[:3], max(other, key=quality)[:3]]


def alternatives(raw, valid, centers, library, model, decode):
    trace = []
    _, fit = select(raw, centers[1], valid, library, 2*estimate(raw, valid)[-1], trace=trace)
    chosen = paths(library, trace, fit["base"])
    result = list(centers)
    for _, index, sign in chosen:
        if index == -1:
            result.extend(centers)
            continue
        flow = expand(library[index], 512)
        obs = warp(raw, flow, .5*sign)
        proposal = decode(obs)
        # Preserve the projected center's large-scale structure, let the new
        # decoder reconstruct occlusion edges rather than warping old textures.
        anchor = warp(centers[1], flow, .5*sign)
        delta = proposal.astype('f')-anchor
        delta -= cv2.GaussianBlur(delta, (0, 0), 8.)
        prior = np.rint(anchor+delta).clip(0, 255).astype('uint8')
        for fraction in (.75, .5, 0.):
            pic = render(obs, prior, model, fraction, conserve=True)
            pic[valid < .999] = raw[valid < .999]
            result.append(pic)
    return np.stack(result), dict(base=fit["base"], paths=chosen)