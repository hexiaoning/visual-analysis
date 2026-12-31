"""Local detail proposals from co-located training exposures."""
import cv2
import numpy as np

SIZE = 24


def describe(p):
    small = p.reshape(-1, 6, 4, 6, 4).mean((2, 4)).reshape(-1, 36)
    small -= small.mean(1, keepdims=True)
    scale = np.sqrt((small*small).mean(1)+16)
    return (small/scale[:, None]).astype('f'), scale


def windows(image):
    return np.lib.stride_tricks.sliding_window_view(image, (SIZE, SIZE), axis=(-2, -1))


def detail(image):
    x = image.astype('f')
    return x-cv2.GaussianBlur(x, (0, 0), 3.)


def transfer(weights, values):
    return np.einsum('bk,bkij->bij', weights, values)


class Library:
    def __init__(self, data):
        if (data.ndim != 4 or data.shape[1] != 5 or data.dtype != np.uint8
                or min(data.shape[2:]) < 96 or not len(data)):
            raise ValueError("Expected byte training exposures N x 5 x H x W")
        y, x = np.mgrid[24:data.shape[2]-47:10, 24:data.shape[3]-47:10]
        self.coords = y.ravel(), x.ravel()
        self.maps = np.stack([[detail(frame) for frame in row] for row in data])
        keys = []
        for row in data:
            keys.append(describe(windows(row[0].astype('f'))[self.coords]))
        self.keys, self.scale = [np.concatenate(q) for q in zip(*keys)]
        if len(self.keys) < 8:
            raise ValueError("Insufficient training patches")
        cv2.setRNGSeed(895)
        self.index = cv2.flann_Index(self.keys, dict(algorithm=1, trees=4))

    def responses(self, patches):
        q, amplitude = describe(patches)
        ids, distances = self.index.knnSearch(q, 8, params=dict(checks=96))
        y, x = self.coords
        row, offset = np.divmod(ids, len(y))
        bank = windows(self.maps)
        matched = bank[row, :, y[offset], x[offset]]
        ratio = np.clip(amplitude[:, None]/self.scale[ids], .5, 2.)
        truth = matched[:, :, 1:]
        avg = truth.mean(2)
        residual = (avg-matched[:, :, 0])*ratio[..., None, None]
        d = self.keys[ids]-q[:, None]
        gram = d@d.transpose(0, 2, 1)
        gram += np.eye(8, dtype='f')*(.4+distances[:, 0]*.15)[:, None, None]
        w = np.linalg.solve(gram, np.ones_like(distances)[..., None])[..., 0]
        w /= w.sum(1, keepdims=True)
        prior = np.exp(-(distances-distances[:, :1])/(1+distances[:, :1]*.5))
        prior /= prior.sum(1, keepdims=True)
        base = transfer(prior, residual)
        out = [base, transfer(w, residual), residual[:, 0]]
        # Select extremes jointly over four times within each training patch.
        delta = (truth-avg[:, :, None])*ratio[..., None, None, None]
        dy, dx = np.gradient(patches, axis=(1, 2))
        lap = patches-cv2.blur(patches.transpose(1, 2, 0), (5, 5)).reshape(24, 24, -1).transpose(2, 0, 1)
        for direction in (dx, dy, lap):
            z = np.einsum('bktij,bij->bkt', delta, direction)
            for t in (z.argmin(2), z.argmax(2)):
                picked = np.take_along_axis(delta, t[..., None, None, None], axis=2)
                out.append(base+transfer(prior, picked[:, :, 0]))
        return np.stack(out, 1)

    def generate(self, image):
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected BGR bytes")
        src = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
        h, w = src.shape
        padded = np.pad(src, SIZE, mode='reflect')
        bank = windows(padded)
        step = SIZE//2
        coords = np.mgrid[0:h+SIZE:step, 0:w+SIZE:step].reshape(2, -1).T
        total = np.zeros((9, *padded.shape), 'f')
        win = np.hanning(SIZE).astype('f')
        win = np.outer(win, win)
        norm = np.zeros_like(padded)
        for j in range(0, len(coords), 128):
            group = coords[j:j+128]
            patches = bank[tuple(group.T)]
            for (y, x), patch in zip(group, self.responses(patches)):
                total[:, y:y+SIZE, x:x+SIZE] += win*patch
                norm[y:y+SIZE, x:x+SIZE] += win
        delta = total[:, SIZE:-SIZE, SIZE:-SIZE]/norm[SIZE:-SIZE, SIZE:-SIZE]
        return np.clip(np.rint(image+delta[..., None]), 0, 255).astype('uint8')


def coefficients(grams, ridge=.015):
    """Fit the mean training residual, with penalties relative to band energy."""
    g = np.asarray(grams, dtype='d')
    if (g.ndim != 4 or g.shape[1:] != (3, 11, 11) or not len(g)
            or not np.isfinite(g).all() or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Expected per-image three-band second moments")
    cov = g.mean(0)
    scale = np.maximum(np.diagonal(cov, axis1=1, axis2=2)[:, :-1], .01)
    matrix = cov[:, :-1, :-1]+ridge*scale[:, :, None]*np.eye(10)
    return np.linalg.solve(matrix, cov[:, :-1, -1:])[..., 0]


def blend(src, proposals, weights):
    from portrait_conditional_detail import pyramid
    if (proposals.shape != (9, 512, 512, 3) or weights.shape != (3, 10)
            or not np.isfinite(weights).all()):
        raise ValueError("Expected nine proposals and a three-band fit")
    x = np.stack(pyramid(src))
    correction = np.einsum('i,ijk->jk', weights[:, 0], x)
    for j, p in enumerate(proposals):
        y = np.stack(pyramid(p))-x
        correction += np.einsum('i,ijk->jk', weights[:, j+1], y)
    def apply(scale):
        return np.rint(src+scale*correction[..., None]).clip(0, 255).astype('uint8')
    return np.stack([apply(scale) for scale in (1., 1.75, 2.5)])
