"""Conditional residual intervals on overlapping patches of a block-mean observation."""
import cv2
import numpy as np

from portrait_patch_motion import forward
from portrait_preimage import BlockMeanCamera


def basis():
    d = cv2.dct(np.eye(12, dtype='f'), flags=cv2.DCT_ROWS)
    return np.stack([np.outer(d[:, i], d[:, k-i]) for k in range(1, 6)
                     for i in range(k+1)]).reshape(20, 144)


def patches(obs):
    if obs.shape != (32, 32) or obs.dtype != np.float32 or not np.isfinite(obs).all():
        raise ValueError("Expected 32px finite luma")
    window = np.lib.stride_tricks.sliding_window_view(np.pad(obs, 3, mode='reflect'), (7, 7))
    x = window.reshape(1024, 49)
    delta = x-x[:, 24:25]
    scale = np.sqrt(36.+np.mean(delta**2, 1))
    return delta/scale[:, None], scale


def targets(y):
    if y.shape != (192, 192) or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("Expected finite 192px training crop")
    obs = y.reshape(32, 6, 32, 6).mean((1, 3))
    x, scale = patches(obs)
    r = y-cv2.resize(obs, (192, 192), interpolation=cv2.INTER_CUBIC)
    rows = np.lib.stride_tricks.sliding_window_view(np.pad(r, 3, mode='reflect'),
                                                    (12, 12))[::6, ::6]
    return x, (rows.reshape(1024, 144)@basis().T)/scale[:, None]


def loss(values, target):
    """Fit a mean and two tilted absolute-error heads for each coefficient."""
    if (values.shape != (len(target), 60) or target.shape != (len(values), 20)
            or not len(values) or not np.isfinite(values).all() or not np.isfinite(target).all()):
        raise ValueError("Expected three predictions for each of twenty coefficients")
    mean, lower, upper = np.split(values, 3, 1)
    err = mean-target
    value = .5*np.sum(err**2)
    gradients = [err]
    for head, q in ((lower, .15), (upper, .85)):
        residual = head-target
        sign = (residual > 0).astype(values.dtype)-q
        value += np.sum(residual*sign)
        gradients.append(sign)
    return float(value/target.size), np.concatenate(gradients, 1)/target.size


def synthesize(coeff):
    if coeff.shape != (1024, 20) or not np.isfinite(coeff).all():
        raise ValueError("Expected one row of DCT coefficients per block")
    tiles = (coeff@basis()).reshape(32, 32, 12, 12)
    out = np.zeros((198, 198), 'f')
    weight = np.zeros_like(out)
    w = np.hanning(14)[1:-1].astype('f')
    for j in range(12):
        for i in range(12):
            area = np.s_[j:j+192:6, i:i+192:6]
            out[area] += tiles[:, :, j, i]*w[j]*w[i]
            weight[area] += w[j]*w[i]
    return (out/weight)[3:-3, 3:-3]


def generate(observation, weights):
    if observation.shape != (32, 32, 3) or observation.dtype != np.uint8:
        raise ValueError("Expected 32px BGR8 observation")
    camera = BlockMeanCamera(16)
    base = cv2.resize(observation.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    x, scale = patches(cv2.cvtColor(observation.astype('f'), cv2.COLOR_BGR2GRAY))
    mean, lo, hi = np.split(forward(x, weights)[2], 3, 1)
    width = .5*np.abs(hi-lo)
    # One coherent phase per face, without selecting each patch independently.
    # The signs are the phases of point impulses at four sub-block locations.
    modes = [np.zeros_like(mean), mean, 2.*mean]
    for i, j in [(4, 4), (7, 7), (4, 7), (7, 4)]:
        signs = np.sign(basis()[:, i*12+j])
        modes.append(1.5*mean+.55*width*signs)
    for mode in modes:
        layer = synthesize(mode*scale[:, None])
        detail = cv2.resize(layer, (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = np.clip(np.rint(base+detail[..., None]), 0., 255.).astype('uint8')
        yield camera.project_smooth(observation, draft)

def transfer_fine(observation, outline, texture, radius=1.25):
    """Add only fine residuals, then restore the exact BGR8 measurement."""
    if (observation.shape != (32, 32, 3) or observation.dtype != np.uint8
            or any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (outline, texture))
            or not .5 <= radius <= 4.):
        raise ValueError("Expected a 32px observation, two 512px candidates and valid radius")
    camera = BlockMeanCamera(16)
    if not all(camera.contains(observation, p) for p in (outline, texture)):
        raise ValueError("Candidates must independently reproduce the input")
    delta = texture.astype('f')-outline
    fine = delta-cv2.GaussianBlur(delta, (0, 0), radius)
    draft = np.rint(np.clip(outline+fine, 0, 255)).astype('uint8')
    return camera.project_smooth(observation, draft)