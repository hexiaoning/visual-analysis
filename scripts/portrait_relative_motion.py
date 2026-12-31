"""Learn relative motion fields from short exposures and probe them on one face."""
import cv2
import numpy as np


def _gray(p):
    if p.shape != (512, 512, 3) or p.dtype != np.uint8:
        raise ValueError("Expected aligned BGR8 portrait")
    return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)


def estimate(raw, refs, support):
    """Training only. Estimate relative flow at 16px spacing on measured pixels."""
    if len(refs) != 4 or support.shape != (512, 512) or not support.any():
        raise ValueError("Four reference frames and measured area required")
    def small(p):
        return cv2.resize(_gray(p), (256, 256), interpolation=cv2.INTER_AREA)
    gray = small(raw)
    mask = cv2.resize(support.astype('f'), (256, 256), interpolation=cv2.INTER_AREA)
    def pool(x):
        return cv2.resize(cv2.GaussianBlur(x, (0, 0), 8.), (32, 32))
    weight = pool(mask)
    flows = []
    for ref in refs:
        f = cv2.calcOpticalFlowFarneback(gray, small(ref), None, .5, 4, 23, 4, 7, 1.5, 0)
        pooled = pool(f*mask[..., None])*2
        drift = pooled.sum((0, 1))/weight.sum()
        local = (pooled - drift*weight[..., None])/np.maximum(.25, weight[..., None])
        flows.append(local)
    result = np.stack(flows)
    return result-result.mean(0)


def basis(groups, count=6):
    """Balance source videos. Return 90th percentile excursions on each axis."""
    if not groups or not 1 <= count <= 16:
        raise ValueError("Expected training groups and valid component count")
    rows = []
    weights = []
    for group in groups:
        if (group.ndim != 5 or group.shape[1:] != (4, 32, 32, 2)
                or not len(group) or not np.isfinite(group).all()):
            raise ValueError("Incomplete motion ensemble")
        x = (group-group.mean(1, keepdims=True)).reshape(-1, 2048)
        rows.append(x)
        weights.append(x/np.sqrt(len(x)))
    samples = np.concatenate(weights)
    if count > len(samples):
        raise ValueError("Too few training frames")
    eig, u = np.linalg.eigh(samples @ samples.T)
    axes = u[:, -count:].T[::-1] @ samples
    axes /= np.maximum(.0001, np.linalg.norm(axes, axis=1, keepdims=True))
    axes[eig[-count:][::-1] <= max(1.e-7, eig[-1]*1.e-6)] = 0
    scale = np.mean([np.quantile(abs(x @ axes.T).reshape(-1, 4, count).max(1), .9,
                                 axis=0) for x in rows], axis=0)
    return (axes*scale[:, None]).reshape(count, 32, 32, 2).astype('f')


def coordinates(axis, gain):
    if (axis.shape != (32, 32, 2) or not np.isfinite(axis).all()
            or not np.isfinite(gain) or gain < 0):
        raise ValueError("Invalid motion parameters")
    field = cv2.resize(axis.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    field[:2] = field[-2:] = field[:, :2] = field[:, -2:] = 0
    # Limit deformation of local geometry in both directions.
    slope = sum(np.abs(np.diff(field, axis=k)).max() for k in (0, 1))
    field *= min(gain, .55/max(float(slope), 1.e-8), 14/max(float(abs(field).max()), 1.e-8))
    grid = np.indices((512, 512), dtype='f')[::-1].transpose(1, 2, 0)
    return grid+field, grid-field


def endpoints(center, axis, gain=1.):
    """One correction of the shared midpoint against simulated exposure."""
    _gray(center)
    maps = coordinates(axis, gain)
    def warp(p, m):
        return cv2.remap(p, m, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    x = center.astype('f')
    residual = x - .5*(warp(x, maps[0])+warp(x, maps[1]))
    latent = x + .45*np.clip(residual, -24, 24)
    return [np.rint(warp(latent, m)).clip(0, 255).astype(np.uint8) for m in maps]

def replay_choice(raw, sharp, axes):
    """Select motion by replay on thumbnail features, without a reference."""
    if axes.shape != (6, 32, 32, 2) or not np.isfinite(axes).all():
        raise ValueError("Expected six finite motion fields")
    def small(im):
        return cv2.resize(_gray(im).astype('f'), (128, 128), interpolation=cv2.INTER_AREA)
    def band(x):
        z = (cv2.GaussianBlur(x, (0, 0), .65)-cv2.GaussianBlur(x, (0, 0), 3.))
        z = z[44:106, 32:96].ravel()
        return z/max(np.linalg.norm(z), 1.e-6)
    target = band(small(raw))
    source = small(sharp)
    grid = np.indices(source.shape, dtype='f')[::-1].transpose(1, 2, 0)
    values = []
    for axis in axes:
        for gain in (1., 2.5):
            # Match the full-resolution displacement limits before downsampling.
            left, right = coordinates(axis, gain)
            field = cv2.resize(left-right, (128, 128), interpolation=cv2.INTER_AREA)/8
            views = [cv2.remap(source, grid+sign*field, None, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE) for sign in (-1, 1)]
            values.append(float(target @ band((sum(views)+source)/3)))
    return np.asarray(values), float(target @ band(source))
