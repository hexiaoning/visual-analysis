"""Infer unsigned local shutter trajectories and render aligned short exposures."""
import cv2
import numpy as np
from scipy.fft import irfft2
from portrait_edge_covariance import analyze, describe, WINDOW, F2


def patches(y):
    if y.ndim != 2 or min(y.shape) < 64 or any(n % 32 for n in y.shape):
        raise ValueError('Expected a luminance grid with 32-pixel steps')
    extended = np.pad(y, 32, mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(
        extended, (64, 64))[::32, ::32].reshape(-1, 64, 64)


def tracks(observation, frames):
    """Reference-only flow labels for training or separate diagnostics."""
    if frames.shape != (4, *observation.shape) or observation.dtype != np.uint8:
        raise ValueError('Expected four grayscale references')
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def grid(frame):
        field = flow.calc(observation, frame, None)
        return cv2.boxFilter(field, -1, (31, 31))[::32, ::32]
    result = np.stack([grid(p) for p in frames], axis=2)
    return np.pad(result, ((0, 1), (0, 1), (0, 0), (0, 0)), mode='edge')


def infer(y, features, labels, neighbors=24):
    """Pool neighboring paths after resolving the reversal ambiguity locally."""
    desc = describe(analyze(patches(y)))
    if (labels.shape != (len(features), 4, 2) or not 1 <= neighbors <= len(features)
            or not np.isfinite(labels).all()):
        raise ValueError('Invalid trajectory bank')
    dist = (desc**2).sum(1)[:, None]+(features**2).sum(1)-2*desc@features.T
    idx = np.argpartition(dist, neighbors-1, axis=1)[:, :neighbors]
    values = labels[idx]
    vectors = values[:, :, -1]-values[:, :, 0]
    norm = np.linalg.norm(vectors, axis=2, keepdims=True)
    unit = vectors/np.maximum(1., norm)
    _, axes = np.linalg.eigh(unit.transpose(0, 2, 1)@unit)
    direction = axes[:, :, -1]
    first = np.argmax(abs(direction), axis=1)
    direction *= np.sign(direction[np.arange(len(first)), first])[:, None]
    dot = np.einsum('nkd,nd->nk', vectors, direction)
    aligned = np.where((dot < 0)[:, :, None, None], values[:, :, ::-1], values)
    aligned = aligned-aligned.mean(2, keepdims=True)
    order = np.argsort(abs(dot), axis=1)
    ranked = aligned[np.arange(len(order))[:, None], order]
    shape = (y.shape[0]//32+1, y.shape[1]//32+1, 4, 2)
    return [p.mean(1).reshape(shape) for p in (ranked, ranked[:, neighbors//2:])]


def transform(field, affine):
    """Map displacements and their locations into aligned coordinates."""
    if field.ndim != 4 or field.shape[2:] != (4, 2) or affine.shape != (2, 3):
        raise ValueError('Expected a grid of paths and a 2x3 crop transform')
    a = affine.astype('f').copy()
    a[:, 2] /= 32
    coords = field.reshape(*field.shape[:2], 8)
    warped = np.stack([cv2.warpAffine(p, a, (17, 17), borderMode=cv2.BORDER_REPLICATE)
                       for p in coords.transpose(2, 0, 1)], axis=-1)
    return warped.reshape(17, 17, 4, 2)@a[:, :2].T


def render(y, field, *, penalty=.04, strength=1.):
    """Estimate a latent center, then synthesize four local motion phases."""
    if (y.shape != (512, 512) or field.shape != (17, 17, 4, 2)
            or not np.isfinite(field).all() or not 0 < penalty <= 1):
        raise ValueError('Invalid crop, local paths or penalty')
    spectrum = analyze(patches(y))
    path = field.astype('f').reshape(-1, 4, 2)
    path -= path.mean(1, keepdims=True)
    # Remove a common translation per frame to preserve the face alignment.
    offset = np.median(path.reshape(17, 17, 4, 2)[6:13, 4:13], axis=(0, 1))
    residual = np.clip(path-offset, -9., 9.)
    fx = np.fft.rfftfreq(64).astype('f')[None, None, :]
    fy = np.fft.fftfreq(64).astype('f')[None, :, None]
    def phase(p):
        return np.exp(-2j*np.pi*(fx*p[:, 0, None, None]+fy*p[:, 1, None, None]))
    centers = [phase(p) for p in path.transpose(1, 0, 2)]
    between = [phase(p) for p in ((path[:, 1:]+path[:, :-1])*.5).transpose(1, 0, 2)]
    h = (sum(centers)+sum(between))/7
    ridge = penalty+1.1*F2
    gain = (h.conj()-np.abs(h)**2)/(np.abs(h)**2+ridge)
    latent = spectrum*(1+strength*gain*np.exp(-5*F2))
    def combine(c):
        tiles = irfft2(c-spectrum)*WINDOW
        out = np.zeros((576, 576), 'f')
        weights = np.zeros_like(out)
        for k, tile in enumerate(tiles):
            i, j = divmod(k, 17)
            region = np.s_[32*i:32*i+64, 32*j:32*j+64]
            out[region] += tile
            weights[region] += WINDOW**2
        return (out[32:-32, 32:-32]/weights[32:-32, 32:-32]).clip(-48, 48)
    yield combine(latent)
    for p in residual.transpose(1, 0, 2):
        yield combine(latent*phase(p))
