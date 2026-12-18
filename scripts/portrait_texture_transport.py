"""Conditional patch residuals from 512px training faces and one 32px observation."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import portrait_aperture_regression as aperture
import portrait_appearance_separation as separation
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera
from portrait_visible_expansion import expand

ROI = np.s_[128:416, 128:384]
LABELS = aperture.LABELS + ('conditional', 'consensus', 'opening', 'closing',
                            'side-a', 'side-b', 'sample-a', 'sample-b')
CAMERA = BlockMeanCamera(16)


def _gray(p):
    return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')


def _null(tiles):
    """Remove only the means that are observable through the block camera."""
    h, w = tiles.shape[-2:]
    view = tiles.reshape(*tiles.shape[:-2], h//16, 16, w//16, 16)
    return (view-view.mean((-3, -1), keepdims=True)).reshape(tiles.shape)


def _normalize(x):
    centered = x-x.mean(1, keepdims=True)
    scale = np.sqrt(64.+np.mean(centered**2, 1, keepdims=True))
    return centered/scale, scale


def _conditional(low, target, high, ridge):
    """Local ridge regression and the innovations left at measured sites."""
    x, contrast = _normalize(low)
    t, gain = _normalize(target.reshape(1, -1))
    factor = np.clip(gain/contrast, .45, 2.)
    y = _null(high).reshape(len(x), -1)*factor
    xm, ym = x.mean(0), y.mean(0)
    x = x-xm
    y = y-ym
    # Solve in the small observed subspace. The output keeps the full
    # 32x32 signal. Excluding the visible DC component prevents double counting.
    reg = x.T@x+np.eye(16, dtype='f')*(len(x)*ridge)
    hat = np.linalg.solve(reg, x.T)
    center = ym+((t-xm)@hat@y)[0]
    noise = y-(x@hat)@y
    return center, noise


def _project(noise, probes):
    """Transport image-wide fields through the patch covariance square root."""
    gram = noise@noise.T/noise.shape[1]
    val, vec = np.linalg.eigh(gram)
    inv = (vec/np.sqrt(np.maximum(0., val)+2.))@vec.T
    # C^(1/2) up to a scalar, applied in the dual sample space.
    z = (probes@noise.T/noise.shape[1])@inv@noise
    rms = np.sqrt(np.mean(noise**2))
    target = np.sqrt(np.mean(z*z, 1, keepdims=True)+1.e-5)
    return z*np.minimum(8., rms/target)


class PatchPrior:
    """Same-location retrieval with a one-block translation tolerance."""

    def __init__(self, train):
        if (not isinstance(train, np.ndarray) or train.ndim != 3 or train.dtype != np.uint8
                or train.shape[1:] != (384, 320) or len(train) < 32):
            raise ValueError("Expected aligned 384x320 luma crops")
        self.train = train
        self.low = train.reshape(len(train), 24, 16, 20, 16).mean((2, 4), dtype='f')
        self.windows = sliding_window_view(self.low, (4, 4), axis=(1, 2))
        ramp = np.sin((np.arange(32, dtype='f')+.5)*np.pi/32)**2
        self.window = np.outer(ramp, ramp)

    def match(self, obs, y, x, count=32):
        # y,x index the upper left block of the output tile, relative to ROI.
        # Stored crops begin at block (4,6), ROI at (8,8).
        a, b = y+3, x+1
        group = self.windows[:, a-1:a+2, b-1:b+2].reshape(-1, 16)
        target = obs[y+7:y+11, x+7:x+11].reshape(1, 16)
        z, s = _normalize(group)
        query, t = _normalize(target)
        cost = np.mean((z-query)**2, axis=1)+.10*np.log(s[:, 0]/t[0, 0])**2
        # At most one crop per training image.
        cost = cost.reshape(-1, 9)
        offset = cost.argmin(1)
        ids = np.argsort(cost.min(1), kind='stable')[:count]
        rows = ids*9+offset[ids]
        top = 16*(a+offset[ids]//3)
        left = 16*(b+offset[ids]%3)
        idx = np.arange(32)
        tiles = self.train[ids[:, None, None], top[:, None, None]+idx[None, :, None],
                           left[:, None, None]+idx[None, None, :]]
        return group[rows], target, tiles.astype('f')

    def apply(self, raw, probes, ridge=.08):
        if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3)
                or raw.dtype != np.uint8 or not .001 <= ridge <= 3.
                or not isinstance(probes, np.ndarray) or probes.ndim != 3
                or probes.shape[1:] != (288, 256) or not np.isfinite(probes).all()):
            raise ValueError("Invalid observation, ridge or probe fields")
        obs = _gray(raw)
        fields = np.zeros((1+len(probes), 288, 256), 'f')
        mass = np.zeros((288, 256), 'f')
        for y in range(17):
            for x in range(15):
                patch = np.s_[16*y:16*y+32, 16*x:16*x+32]
                low, target, high = self.match(obs, y, x)
                mean, noise = _conditional(low, target, high, ridge)
                fields[0][patch] += mean.reshape(32, 32)*self.window
                if len(probes):
                    guide = probes[:, patch[0], patch[1]].reshape(len(probes), -1)
                    moved = _project(noise, guide)
                    fields[1:, patch[0], patch[1]] += moved.reshape(-1, 32, 32)*self.window
                mass[patch] += self.window
        return _null(fields/np.maximum(.08, mass))


def fields(raw, parents, prior, ridge):
    if (len(parents) != 5 or not all(CAMERA.contains(raw, q) for q in parents)
            or raw.shape != (32, 32, 3)):
        raise ValueError("Five registered decodes required")
    h = _null(np.array([_gray(p[ROI]) for p in parents]))
    # The shared random field is drawn once for the whole face, never
    # independently at patch boundaries. No reference image seeds it.
    draw = np.random.default_rng(712).normal(size=h.shape[1:]).astype('f')
    draw = cv2.GaussianBlur(draw, (0, 0), 1.7)*24.
    probes = np.stack([h.mean(0), h[1]-h[2], h[3]-h[4], _null(draw)])
    center, common, opening, lateral, sample = prior.apply(raw, probes, ridge)
    return center, common, opening, lateral, sample


def variants(raw, parents, prior, ridge):
    center, common, opening, lateral, sample = fields(raw, parents, prior, ridge)
    y, x = np.indices(center.shape, dtype='f')
    weight = np.clip(np.minimum.reduce([y, x, 287-y, 255-x])/22., 0., 1.)
    weight = weight**2*(3.-2.*weight)
    def render(j, z, blend):
        # Retain the coherent high-frequency phase of a registered decode.
        # Do not normalize contrast independently at sensor block boundaries.
        base = _gray(parents[j][ROI])
        wanted = cv2.resize(_gray(raw), (512, 512), interpolation=cv2.INTER_CUBIC)[ROI].copy()
        wanted += z-_null(wanted)
        delta = wanted-base
        delta -= cv2.GaussianBlur(delta, (0, 0), 7.)
        p = parents[j].copy()
        shift = weight*blend*65.*np.tanh(delta/65.)
        p[ROI] = np.rint(p[ROI].astype('f')+shift[..., None]).clip(0, 255)
        return project_face(raw, parents[0], p)
    yield render(0, center, .60)
    yield render(0, center+common, .67)
    for a, b, direction in ((1, 2, opening), (3, 4, lateral), (0, 0, sample)):
        yield render(a, center+.54*common+1.18*direction, .64)
        yield render(b, center+.54*common-1.18*direction, .64)


def select(pics, infer):
    if len(pics) != 13:
        raise ValueError("Expected five initial faces and eight hypotheses")
    raw = CAMERA.forward(pics[0])
    if not all(CAMERA.contains(raw, p) for p in pics):
        raise ValueError("Inconsistent replay")
    graph = separation.choose(pics, infer)
    graph['free'] = graph['ids']
    graph['ids'] = list(graph['core'])
    graph['expanded'] = expand(graph)
    graph['ids'] = graph['expanded'][:5]
    return graph


def predict(raw, bank, upsample, decode, prior, ridge, infer, *, high_recall=False):
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents+list(variants(raw, parents, prior, ridge))
    result = select(pics, infer)
    return [(LABELS[i], pics[i]) for i in result['expanded' if high_recall else 'ids']]
