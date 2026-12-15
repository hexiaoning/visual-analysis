"""Single-image research portfolio with replay and regional appearance checks."""
from dataclasses import dataclass

import numpy as np

from portrait_common_aperture import fit_common
from portrait_constrained_pair import bounded_pair
from portrait_grid_exposure import GridExposure, adjust_endpoints
from portrait_midpoint_refinement import midpoint_terms


@dataclass(frozen=True)
class Hypothesis:
    pixels: np.ndarray
    shutter: np.ndarray
    route: str
    head: int
    rms: float
    peak: float


def alternatives(raw, infer, render):
    """Yield groups in order of preference, taking only the image and two models.

    infer(raw) supplies the exchange and initial four-corner motion estimates.
    render(raw, parameters) returns a pair of RGB8 predictions and one shutter.
    """
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[-1] != 3 or min(raw.shape[:2]) < 2:
        raise ValueError("Expected a nonempty native RGB8 image")
    fits = np.asarray(infer(raw), dtype=np.float64)
    if (fits.shape != (2, 4, 3) or not np.isfinite(fits).all()
            or np.any(fits[:, :, 0] <= 0.) or np.any(fits[:, :, 2] <= 0.)):
        raise ValueError("Expected two positive motion fits")

    def generate(params):
        pair, k = render(raw, params.copy())
        if pair.shape != (2, *raw.shape) or pair.dtype != np.uint8:
            raise ValueError("Expected two quantized predictions")
        return pair, k, GridExposure(raw.shape[:2], k)

    def solve(frames, taps, camera, name, budget=96):
        return [Hypothesis(pic, taps, name, head, a, b)
                for head, _, pic, a, b in bounded_pair(raw, frames, camera, steps=budget)]

    pair, taps, lens = generate(fits[0])
    yield [Hypothesis(pic, taps, 'joint', i, a, b)
           for i, pic, a, b in adjust_endpoints(raw, pair, lens)]
    yield solve(pair, taps, lens, 'bound')
    other, second, camera = generate(fits[1])
    _, _, change, _ = midpoint_terms(raw, other, camera, ridge=.003, deadband=0.)
    yield solve(other.astype(np.float32)+1.5*change, second, camera, 'alternate')
    common = fit_common(raw, pair, taps)
    yield solve(pair, common, GridExposure(raw.shape[:2], common), 'common')
    for j, fit in enumerate(fits):
        for ratio in (.82, .64, .46, .32, .25):
            shorter = fit.copy()
            shorter[:, 0] *= ratio
            yield solve(*generate(shorter), f'short/{j}/{ratio}', 48)


def first_pair(raw, infer, render):
    """Retain endpoints from a single shutter. A sole feasible image is allowed."""
    fallback = []
    for group in alternatives(raw, infer, render):
        valid = [item for item in group if not np.array_equal(item.pixels, raw)]
        if len(valid) == 2:
            return valid[::-1]
        if valid and not fallback:
            fallback = valid
    return fallback


def select(group, compare, threshold):
    """Keep both only when a matching local view differs in both directions.

    compare(source, candidate) returns {(side, facial_region): distance} using
    the source's landmarks. An unresolved layout returns an empty dictionary.
    The threshold is a comparison rule, not an identity probability.
    """
    if len(group) > 2 or not np.isfinite(threshold) or threshold < 0.:
        raise ValueError("Expected at most two images and a finite threshold")
    if len(group) < 2 or np.array_equal(group[0].pixels, group[1].pixels):
        return group[:1], {}
    left, right = (item.pixels for item in group)
    forward, backward = compare(left, right), compare(right, left)
    gaps = {}
    for key in sorted(forward.keys() & backward.keys()):
        side, region = key
        if region not in ('eye-left', 'eye-right', 'nose', 'mouth'):
            continue
        a, b = forward[key], backward[key]
        if np.isfinite([a, b]).all():
            gaps[f'{side}:{region}'] = float(min(a, b))
    return (group if max(gaps.values(), default=0.) > threshold else group[:1]), gaps
