"""Edge-aware deconvolution with robust penalties on intensity and colour increments."""
import numpy as np

from portrait_edge_reversal import gradients, transpose, proposals as fallback
from portrait_grid_exposure import GridExposure
from portrait_visible_portfolio import Hypothesis, select


def solve(raw, anchor, lens, scale=1., steps=120):
    """Minimize replay error with smooth absolute penalties and a weak learned anchor.

    The two penalties saturate separately at strong edges. The first exempts
    gradient components along the observed edge. The second suppresses false
    colour. The returned integer array still requires an independent replay.
    """
    if (raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3
            or min(raw.shape[:2]) < 2 or np.shape(anchor) != raw.shape
            or not np.isfinite(anchor).all() or np.min(anchor) < 0 or np.max(anchor) > 255
            or not np.isfinite(scale) or not 0. < scale <= 1.
            or not isinstance(steps, int) or steps < 1):
        raise ValueError("Expected RGB8, a finite 0..255 anchor and a positive scale <= 1")
    x = np.asarray(anchor, np.float32)
    guide = gradients(raw.astype(np.float32))
    unit = guide/np.sqrt(np.sum(guide*guide, axis=(0, 3), keepdims=True)+8.)
    ones = np.ones_like(x)
    bound = float(lens.forward(ones).max())*float(lens.adjoint(ones).max())
    if not 0. < bound < float("inf"):
        raise ValueError("Invalid exposure")
    # ||D||² <= 8 and the two penalty weights sum to less than .02.
    rate = .99/(bound+.16*scale+.00012)
    current = last = x
    for i in range(steps):
        g = gradients(current)
        along = np.sum(g*unit, axis=(0, 3), keepdims=True)
        residual = g-unit*np.maximum(0., along)
        dc = g-g.mean(axis=-1, keepdims=True)
        edge = np.sqrt(1.+(residual**2).sum(axis=(0, 3), keepdims=True)/72.)
        chroma = np.sqrt(1.+(dc**2).sum(axis=(0, 3), keepdims=True)/48.)
        penalty = (.0018*residual/edge+.018*dc/chroma)*scale
        data = lens.adjoint(lens.forward(current)-raw)
        update = data+transpose(penalty)+.00012*(current-x)
        result = np.clip(current-rate*update, 0., 255.)
        current = result+(i/(i+3.))*(result-last)
        last = result
    return np.uint8(np.rint(last))


def restore(raw, infer, render, compare, threshold):
    """Try two strengths and retain only visibly different replay-compatible results."""
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3 or min(raw.shape[:2]) < 2:
        raise ValueError("Expected nonempty RGB8")
    fits = np.asarray(infer(raw), dtype=np.float64)
    if (fits.shape != (2, 4, 3) or not np.isfinite(fits).all()
            or np.any(fits[:, :, (0, 2)] <= 0.)):
        raise ValueError("Expected two calibrated motion fits")
    pair, taps = render(raw, fits[0].copy())
    if pair.shape != (2, *raw.shape) or pair.dtype != np.uint8 or np.shape(taps)[:1] != (4,):
        raise ValueError("Expected two RGB8 hypotheses and four kernels")
    lens = GridExposure(raw.shape[:2], taps)
    group = []
    for scale in (1., .25):
        photo = solve(raw, pair.mean(axis=0), lens, scale)
        if np.array_equal(raw, photo) or any(np.array_equal(photo, h.pixels) for h in group):
            continue
        rms, peak = lens.replay(photo, raw)
        if rms <= .0055 and peak <= .018:
            group.append(Hypothesis(photo, taps, f"robust/{scale}", -1, rms, peak))

    if not group:
        def cached(image, params):
            if np.array_equal(params, fits[0]):
                return pair, taps
            return render(image, params)
        group = fallback(raw, lambda _: fits, cached)
    return select(group, compare, threshold)
