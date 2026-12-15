"""Regularize deconvolution with signed colour edges observed in a single blur."""
import numpy as np

from portrait_grid_exposure import GridExposure
from portrait_visible_portfolio import Hypothesis, first_pair, select


def gradients(frame):
    return np.stack((np.diff(frame, axis=0, append=frame[-1:]),
                     np.diff(frame, axis=1, append=frame[:, -1:])), axis=0)


def transpose(field):
    out = -field.sum(axis=0)
    out[1:] += field[0, :-1]
    out[:, 1:] += field[1, :, :-1]
    out[-1] += field[0, -1]
    out[:, -1] += field[1, :, -1]
    return out


def edge_solution(raw, anchor, lens, *, ridge=.00018, penalty=.0006, chroma=0., steps=96):
    """Accelerated projected descent with the measured gradient as a one-sided guide.

    At each pixel u is the softened six-component spatial colour gradient.
    Penalize (||Dx||² - max(0, u·Dx)²)/2. Aligned gradients can grow, while
    opposing ones pay the full cost. The positive exposure and ||D||² <= 8
    bound the step size. Callers must check the final rounded pixels.
    """
    if (raw.dtype != np.uint8 or raw.shape != anchor.shape or raw.ndim != 3
            or raw.shape[-1] != 3 or min(raw.shape[:2]) < 2
            or not np.isfinite(anchor).all() or np.any(anchor < 0) or np.any(anchor > 255) or not np.isfinite([ridge, penalty, chroma]).all()
            or min(ridge, penalty, chroma) < 0. or not isinstance(steps, int) or steps < 1):
        raise ValueError("Expected aligned RGB8 observation, finite anchor and nonnegative weights")
    anchor = np.float32(anchor)
    signal = gradients(raw.astype(np.float32))
    support = signal / np.sqrt((signal**2).sum(axis=(0, 3), keepdims=True) + 14.)
    ex = np.ones_like(anchor)
    bound = float(lens.forward(ex).max()) * float(lens.adjoint(ex).max())
    if not 0. < bound < float('inf'):
        raise ValueError("Invalid exposure")
    rate = .99/(bound + ridge + 8.*(penalty+chroma))
    current = last = anchor
    for j in range(steps):
        grad = gradients(current)
        along = (grad*support).sum(axis=(0, 3), keepdims=True)
        force = grad - support*np.maximum(0., along)
        update = lens.adjoint(lens.forward(current)-raw)
        # Orthogonal projection onto the two colour axes perpendicular to grey.
        # A grey edge therefore receives no extra penalty.
        colour = grad - grad.mean(axis=3, keepdims=True)
        update += ridge*(current-anchor) + transpose(penalty*force+chroma*colour)
        result = np.clip(current-rate*update, 0., 255.)
        current = result+(j/(j+3.))*(result-last)
        last = result
    return np.uint8(np.rint(last))


def proposals(raw, infer, render):
    """Pair a colour-regularized reconstruction with a smoother alternative."""
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3 or min(raw.shape[:2]) < 2:
        raise ValueError("Expected a nonempty RGB8 image")
    fits = np.asarray(infer(raw), dtype=np.float64)
    if (fits.shape != (2, 4, 3) or not np.isfinite(fits).all()
            or np.any(fits[:, :, (0, 2)] <= 0.)):
        raise ValueError("Expected two positive motion fits")
    pair, taps = render(raw, fits[0].copy())
    if pair.shape != (2, *raw.shape) or pair.dtype != np.uint8:
        raise ValueError("Expected two RGB8 predictions")
    if np.shape(taps)[:1] != (4,):
        raise ValueError("Expected four calibrated corner kernels")
    lens = GridExposure(raw.shape[:2], taps)
    anchor = pair.mean(axis=0)
    group = []
    for route, ridge, penalty, chroma in (('colour', .00006, .00035, .012),
                                          ('edge', .00018, .0006, 0.),
                                          ('smooth', .0005, .010, 0.)):
        if group and route == 'edge':
            continue
        photo = edge_solution(raw, anchor, lens, ridge=ridge, penalty=penalty, chroma=chroma)
        if np.array_equal(photo, raw) or any(np.array_equal(photo, h.pixels) for h in group):
            continue
        rms, peak = lens.replay(photo, raw)
        if rms <= .0055 and peak <= .018:
            group.append(Hypothesis(photo, taps, route, -1, rms, peak))
    if group:
        return group

    def cached(image, params):
        if np.array_equal(params, fits[0]):
            return pair, taps
        return render(image, params)

    return first_pair(raw, lambda _: fits, cached)


def restore(raw, infer, render, compare, threshold):
    """Return the retained images with mutual local distances for inspection."""
    return select(proposals(raw, infer, render), compare, threshold)
