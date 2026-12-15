"""Find camera-consistent integer endpoints while retaining predicted differences."""
from hashlib import sha256

import numpy as np


def _excess(error, radius, cap):
    clipped = np.clip(error, -cap, cap)
    if np.mean(clipped**2, dtype=np.float64) <= radius**2:
        return error-clipped
    # Project onto the intersection of a cube and a concentric Euclidean ball.
    low, high = 0., 1.
    for _ in range(14):
        scale = .5*(low+high)
        if np.mean(np.minimum((scale*error)**2, cap**2), dtype=np.float64) > radius**2:
            high = scale
        else:
            low = scale
    return error-np.clip(low*error, -cap, cap)


def bounded_pair(raw, pair, lens, *, steps=96, coupling=.55, rms=.0055, peak=.018):
    """Return the first feasible rounded image per head, dropping duplicates.

    Coupling adds a penalty to the *mean* of the two sensor residuals.
    It encourages a common exposure without forcing equal sharp images.
    """
    if (raw.dtype != np.uint8 or raw.ndim != 3 or not raw.size or raw.shape[-1] != 3
            or pair.shape != (2, *raw.shape) or not np.isfinite(pair).all()
            or not isinstance(steps, int) or steps < 0
            or not np.isfinite([coupling, rms, peak]).all() or not 0. <= coupling <= 1.
            or not 0. < rms <= peak <= 1.):
        raise ValueError("Expected a finite pair, RGB8 input and valid replay bounds")
    state = pair.astype(np.float32).clip(0., 255.)
    anchor = state
    ones = np.ones_like(raw, dtype=np.float32)
    norm = float(lens.forward(ones).max())*float(lens.adjoint(ones).max())
    if not 0. < norm < float('inf'):
        raise ValueError("Invalid positive camera")
    rate = .97/((1.+coupling)*norm)
    seen = set()
    done = set()
    momentum = 1.
    for j in range(steps+1):
        if j % 8 == 0 or j == steps:
            for head in range(2):
                if head in done:
                    continue
                image = np.uint8(np.rint(anchor[head]))
                a, b = lens.replay(image, raw)
                if a > rms or b > peak:
                    continue
                done.add(head)
                key = sha256(image.tobytes()).digest()
                if key not in seen:
                    seen.add(key)
                    yield head, j, image, a, b
            if len(done) == 2 or j == steps:
                return
        residual = [lens.forward(frame)-raw for frame in state]
        shared = .5*coupling*(residual[0]+residual[1])
        gradients = [lens.adjoint(_excess(r, .92*255.*rms, .90*255.*peak)+shared)
                     for r in residual]
        update = np.clip(state-rate*np.stack(gradients), 0., 255.)
        factor = .5*(1.+np.sqrt(1.+4.*momentum**2))
        state = update+float((momentum-1.)/factor)*(update-anchor)
        anchor = update
        momentum = factor
