"""Fixed-point four-corner camera on the native RGB8 grid for paired refinement."""
from hashlib import sha256

import cv2
import numpy as np
from scipy.sparse import coo_matrix

from portrait_midpoint_refinement import midpoint_terms


UNITS = 1 << 20


def _weights(h, w):
    x = np.tile(np.linspace(0., 1., w, dtype=np.float32), (h, 1))
    y = np.tile(np.linspace(0., 1., h, dtype=np.float32)[:, None], (1, w))
    x = cv2.GaussianBlur(x, (0, 0), max(1., w/42)).clip(0., 1.)
    y = cv2.GaussianBlur(y, (0, 0), max(1., h/42)).clip(0., 1.)
    return np.stack(((1.-x)*(1.-y), x*(1.-y), (1.-x)*y, x*y)).astype(np.float64)


class GridExposure:
    """Sparse forward and transpose operators for small, aligned portrait crops.

    The inverse solver uses the mean of outward-rounded fixed-point operators.
    Replay uses the original float field and direct filtering instead.
    """

    def __init__(self, shape, counts):
        k = np.asarray(counts)
        if (len(shape) != 2 or min(shape) < 2 or k.ndim != 3 or len(k) not in (1, 4)
                or any(n % 2 != 1 for n in k.shape[1:]) or k.dtype.kind not in 'iu'
                or np.any(k < 0) or np.any(k > UNITS) or np.any(k.sum((1, 2)) != UNITS)):
            raise ValueError("Expected one or four normalized integer camera kernels")
        h, w = shape
        self.shape = (h, w, 3)
        self.kernels = k.astype(np.float64)/UNITS
        weights = _weights(h, w) if len(k) == 4 else np.ones((1, h, w))
        self.field = weights/weights.sum(axis=0)
        scale = UNITS if len(k) == 4 else 1
        lo = np.floor(self.field*scale).astype(np.int64)
        hi = np.ceil(self.field*scale).astype(np.int64)
        k = k.astype(np.int64)
        r, s = np.array(k.shape[1:])//2
        y = np.pad(np.arange(h), r, mode='reflect')
        x = np.pad(np.arange(w), s, mode='reflect')
        active = np.argwhere(k.any(axis=0))
        cols = np.stack([(w*y[i:i+h, None]+x[None, j:j+w]).ravel() for i, j in active])
        rows = np.tile(np.arange(h*w), len(active))
        stamps = k[:, active[:, 0], active[:, 1]].T

        def matrix(limits):
            coeff = stamps @ limits.reshape(len(k), -1)
            result = coo_matrix((coeff.ravel(), (rows, cols.ravel())), shape=(h*w, h*w)).tocsr()
            result.eliminate_zeros()
            return result

        lower = matrix(lo)
        upper = matrix(hi)
        # Preserve the same sparse column order even if a lower bound is zero.
        self.matrix = (lower.astype(np.float32)+upper.astype(np.float32))*(.5/(scale*UNITS))
        self.matrix.sort_indices()
        self.transpose = self.matrix.T.tocsr()

    def _check(self, image):
        if image.shape != self.shape or not np.isfinite(image).all():
            raise ValueError("Expected aligned finite image")

    def forward(self, image):
        self._check(image)
        return (self.matrix @ image.reshape(-1, 3)).reshape(self.shape)

    def adjoint(self, image):
        self._check(image)
        return (self.transpose @ image.reshape(-1, 3)).reshape(self.shape)

    def replay(self, photo, raw):
        """Return normalized RMS and peak after reblurring the actual integer output."""
        self._check(photo)
        self._check(raw)
        if photo.dtype != np.uint8 or raw.dtype != np.uint8:
            raise ValueError("Replay requires quantized RGB8 pixels")
        signal = photo.astype(np.float64)
        prediction = sum(m[..., None]*cv2.filter2D(signal, -1, k, borderType=cv2.BORDER_REFLECT_101)
                         for m, k in zip(self.field, self.kernels, strict=True))
        error = (prediction-raw)/255.
        return float(np.sqrt(np.mean(error**2))), float(np.max(np.abs(error)))


def _accepted(lens, raw, tag, target, seen):
    photo = np.rint(target.clip(0., 255.)).astype(np.uint8)
    key = sha256(photo.tobytes()).digest()
    if key in seen:
        return
    seen.add(key)
    rms, peak = lens.replay(photo, raw)
    if rms <= .0055 and peak <= .018:
        yield tag, photo, rms, peak


def adjust_endpoints(raw, pair, lens):
    """Correct both endpoints with the same change, then check each separately."""
    _, _, change, _ = midpoint_terms(raw, pair, lens, ridge=.003, deadband=0.)
    seen = set()
    for index, endpoint in enumerate(pair):
        yield from _accepted(lens, raw, index, np.float32(endpoint)+1.5*change, seen)


def refine_pair(raw, pair, lens):
    """Stream unique quantized alternatives from a single matched pair and camera."""
    seen = set()
    for ridge in (.0003, .001, .003, .01):
        center, gap, change, _ = midpoint_terms(raw, pair, lens, ridge=ridge, deadband=0.)
        for gain in (1., 1.5, 2., 2.5):
            for scale in (-1., 0., 1.):
                target = center+scale*gap+gain*change
                yield from _accepted(lens, raw, (ridge, gain, scale), target, seen)
