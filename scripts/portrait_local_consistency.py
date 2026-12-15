"""Spatially adaptive combinations of symmetry-aligned portrait estimates."""
import cv2
import numpy as np


def _strength(values, sigma=1.5):
    power = np.mean(np.square(values), axis=-1)
    return np.sqrt(.04 + cv2.GaussianBlur(power, (0, 0), sigma))[..., None]


def _standardize(values):
    lo, hi = np.percentile(values, [15, 85])
    return np.clip((values - (lo+hi)/2) * (2/max(.001, hi-lo)), -1., 1.)


def regional_signals(raw, stack, base):
    """Estimate local activity and disagreement without opening a target."""
    _check_inputs(raw, stack, base)
    a, b = np.mean(stack, axis=0)
    gap = b-a
    disagreement = np.std(stack[:, 1]-stack[:, 0], axis=0)
    x = np.float32(raw)
    light = cv2.GaussianBlur(x.mean(axis=2), (0, 0), 1.5)[..., None]
    texture = _strength(x-cv2.GaussianBlur(x, (0, 0), 1.1))
    predicted = _strength(gap)
    return a, gap, {
        "agreement": _standardize(np.log(predicted/_strength(disagreement))),
        "texture": _standardize(np.log(texture)),
        "contrast": _standardize(np.log(predicted/texture)),
        "brightness": _standardize(light),
        "correction": _standardize(np.log(_strength(a-base)/predicted)),
    }


def _check_inputs(raw, stack, base):
    if (raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3 or not raw.size
            or base.shape != raw.shape or base.dtype != np.uint8
            or stack.shape != (8, 2, *raw.shape) or stack.dtype not in (np.float32, np.float64)
            or not np.isfinite(stack).all()):
        raise ValueError("Expected eight aligned pairs on the input RGB8 grid")


def _check_mask(raw, mask):
    if (mask.shape != (*raw.shape[:2], 1) or not np.isfinite(mask).all()
            or mask.min() < 0 or mask.max() > 1):
        raise ValueError("Expected a finite mask on the input grid")


def decompose(delta):
    """Split an OpenCV BGR correction into two luminance bands and a color residual."""
    if delta.ndim != 3 or delta.shape[-1] != 3 or not np.isfinite(delta).all():
        raise ValueError("Expected a three-channel residual")
    value = delta.astype(np.float32)
    luminance = value @ np.float32([.114, .587, .299])
    smooth = cv2.GaussianBlur(luminance, (0, 0), .8)
    return smooth[..., None], (luminance-smooth)[..., None], value-luminance[..., None]


def signal_proposals(raw, stack, base, mask):
    _check_mask(raw, mask)
    a, gap, maps = regional_signals(raw, stack, base)
    center = a-base
    yield "direct", a
    for name, signal in maps.items():
        for sign in (-1, 1):
            for mode in ("gap", "base", "both", "outside"):
                strength = sign * signal
                alpha = .4 + .1*mask
                beta = .85 + .15*mask
                if mode in ("both", "gap"):
                    beta = beta + .32*strength
                if mode in ("both", "base"):
                    alpha = alpha + .24*strength
                if mode == "outside":
                    beta = .75 + .25*mask + .48*strength*(1-mask)
                    alpha = .25 + .25*mask
                yield f"{name}/{sign}/{mode}", base + alpha*center + beta*gap


def band_proposals(raw, stack, base, mask):
    _check_mask(raw, mask)
    _check_inputs(raw, stack, base)
    first, second = stack.mean(axis=0)
    low, high, color = decompose(first-base)
    slow, fast, shade = decompose(second-first)
    alpha = .25 + .25*mask
    beta = .75 + .25*mask
    for chroma in (-.4, 0., .5, 1.):
        for low_gain in (.25, 1., 1.75):
            for high_gain in (.6, 1., 1.4):
                luminance = alpha*(low_gain*low+high_gain*high)
                offset = beta*(low_gain*slow+high_gain*fast)
                yield f'bands/{chroma}/{low_gain}/{high_gain}', (
                    base + luminance + offset + chroma*color + beta*shade)


def adaptive_proposals(raw, stack, base, mask):
    _check_mask(raw, mask)
    first, delta, maps = regional_signals(raw, stack, base)
    low, high, color = decompose(first-base)
    slow, fast, shade = decompose(delta)
    for response in (0., .6, 1., 1.5):
        signal = response * maps['correction']
        for gain in (1., 1.25, 1.5, 1.8):
            for outside in (.25, .4):
                alpha = outside + (.5-outside)*mask - .24*signal
                beta = (.5+outside) + (.5-outside)*mask - .32*signal
                for chroma in (.75, 1.25):
                    yield f"weighted/{response}/{gain}/{outside}/{chroma}", (
                        base + alpha*(low+gain*high) + beta*(slow+gain*fast+shade) + chroma*color)


def color_proposals(raw, stack, base, mask):
    _check_mask(raw, mask)
    _check_inputs(raw, stack, base)
    first, second = stack.mean(axis=0)
    low, high, color = decompose(first-base)
    slow, fast, shade = decompose(second-first)
    alpha = .25 + .25*mask
    beta = .75 + .25*mask
    trend = alpha*low + beta*(slow + shade)
    texture = alpha*high + beta*fast
    chroma = cv2.GaussianBlur(color, (0, 0), .9)
    for k in (1.25, 1.5, 1.75):
        for color_gain in (1., 1.5, 2., 2.5):
            for j, (slow_gain, chroma_gain) in enumerate(((.75, 1.), (1., 1.), (1.25, 1.), (1., .4))):
                yield f'color/{k}/{color_gain}/{j}', (
                    base + slow_gain*trend + k*texture + color_gain*(chroma + chroma_gain*(color-chroma)))
