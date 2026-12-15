"""Compare sets of single-photo hypotheses under uncertainty in local contours."""
from itertools import combinations

import cv2
import numpy as np

import portrait_residual_modes as modes


def _view(pic):
    if pic.dtype != np.uint8 or pic.shape not in ((128, 128, 3), (512, 512, 3)):
        raise ValueError("Expected a BGR8 preview or full prediction")
    if len(pic) != 128:
        pic = cv2.resize(pic, (128, 128), interpolation=cv2.INTER_AREA)
    return np.float32(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY))


def _band(tile, sigmas):
    return cv2.GaussianBlur(tile, (0, 0), sigmas[0])-cv2.GaussianBlur(tile, (0, 0), sigmas[1])


def _zone(preview, tiles, model, i):
    """Linear response to the mean and to one SD of each fitted factor."""
    crop = preview[modes._roi(i)]
    query, scale = modes._features(crop[None])
    weights = modes._weights(query, model[f'centers{i}'])[0]
    factors = model[f'factors{i}']*np.sqrt(weights[:, None, None])*scale.item()
    factors = factors.reshape(-1, *crop.shape)
    y, x = np.indices(crop.shape)
    margin = np.minimum.reduce([y, x, crop.shape[0]-1-y, crop.shape[1]-1-x])
    taper = np.float32(np.minimum(margin/4., 1.))
    result = 0.
    for sigmas, weight in (((.5, 1.55), .6), ((1., 3.), .4)):
        def features(planes):
            return np.stack([(_band(a, sigmas)*taper).ravel() for a in planes])

        basis = features([crop, *factors])
        vectors = features(tiles)
        # Use each candidate's own energy. The unknown target's energy is
        # estimated once per zone and frequency band for all hypotheses.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        rhs = vectors/np.maximum(norms, np.sqrt(crop.size))
        power = max(float(np.linalg.norm(basis)), np.sqrt(crop.size))
        result += weight*(basis@rhs.T)/power
    return result


def responses(preview, candidates, model):
    """Map local error factors to predicted contour agreement for each candidate."""
    if not 1 <= len(candidates) <= 12:
        raise ValueError("Expected one to twelve candidate images")
    common = _view(preview)
    pictures = [_view(pic) for pic in candidates]
    zones = []
    for i in range(len(modes.ZONES)):
        tiles = [pic[modes._roi(i)] for pic in pictures]
        zones.append(_zone(common, tiles, model, i))
    return np.stack(zones)


def samples(response, spread=1., count=1024):
    """Antithetic draws preserve the exact mean. All proposals see the same draws."""
    spread = np.asarray(spread, dtype=np.float32)
    if (response.ndim != 3 or min(response.shape) < 1 or not np.isfinite(response).all()
            or count < 2 or count % 2 or spread.shape not in ((), (response.shape[0],))
            or not np.isfinite(spread).all() or np.any(spread < 0.)):
        raise ValueError("Invalid response, spread or sample count")
    rng = np.random.default_rng(633)
    scaled = response[:, 1:]*spread.reshape(-1, 1, 1)
    factors = scaled.reshape(-1, response.shape[-1])
    coords = rng.standard_normal((count//2, len(factors)), dtype=np.float32)
    changes = (coords@factors)/len(response)
    return response[:, 0].mean(axis=0)+np.vstack([changes, -changes])


# RMS of the standardized errors in paired differences on 48 calibration
# portraits under the two block cameras, in eye / nose / mouth order.
SPREAD = {16: (.92, .91, .98), 32: (1.16, 1.35, .90)}


def loss(regret):
    """Penalize the mean and the worst-covered tenth of sampled appearances."""
    n = max(1, len(regret)//10)
    return .5*float(regret.mean()+np.partition(regret, -n)[-n:].mean())


def choose(scores, limit, different, *, required=(0,), eligible=None):
    """Minimize missed agreement. A single candidate must cover all regions of a draw."""
    if (scores.ndim != 2 or not 1 <= scores.shape[1] <= 12 or not len(scores)
            or not np.isfinite(scores).all() or not isinstance(limit, int) or limit < 1):
        raise ValueError("Expected a nonempty finite score matrix and a positive limit")
    allowed = tuple(range(scores.shape[1])) if eligible is None else tuple(eligible)
    fixed = tuple(required)
    if (not allowed or len(set(allowed)) != len(allowed) or len(set(fixed)) != len(fixed)
            or len(fixed) > limit or not set(fixed).issubset(allowed)
            or any(k not in range(scores.shape[1]) for k in allowed)):
        raise ValueError("Invalid candidate subset")
    target = scores[:, allowed].max(axis=1)
    pool = [i for i in allowed if i not in fixed and all(different(i, j) for j in fixed)]
    incompatible = set()
    if limit > len(fixed)+1:
        incompatible = {pair for pair in combinations(pool, 2) if not different(*pair)}
    for size in range(min(limit-len(fixed), len(pool)), -1, -1):
        best = None
        for tail in combinations(pool, size):
            if not tail and not fixed or any(p in incompatible for p in combinations(tail, 2)):
                continue
            group = fixed+tail
            attained = scores[:, group].max(axis=1)
            proposal = loss(target-attained), -float(attained.mean()), group
            if best is None or proposal < best:
                best = proposal
        if best is not None:
            return best[2]
    raise ValueError("No eligible group")


def estimate(preview, images, model, side):
    if side not in SPREAD:
        raise ValueError("Unknown observation scale")
    return samples(responses(preview, images, model), spread=SPREAD[side])
