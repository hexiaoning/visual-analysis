"""Estimate residual spatial phase from gradients at several scales of an exact preimage."""
import cv2
import numpy as np

from portrait_feature_fidelity_1051 import camera_for


def fields(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('Expected BGR8 portrait')
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')

    def avg(z):
        cell = cv2.resize(z, (64, 64), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(cell, (0, 0), .85)

    layers = [cv2.GaussianBlur(y, (0, 0), s) for s in (.75, 1.6, 3., 5., 8.)]
    bands = [a-b for a, b in zip(layers, layers[1:])]
    grad = [np.stack([cv2.Sobel(z, -1, i, 1-i, scale=.125) for i in (1, 0)], -1)
            for z in layers]
    channels = []
    for b in grad:
        for x in (b, b/(1.+np.linalg.norm(b, axis=-1, keepdims=True))):
            channels.append((x, avg((x*x).sum(-1))+.02))
    features = []
    for a in bands:
        energy = avg(a*a)+.4
        for x, power in channels:
            # A shift creates an odd component in the cross-scale correlation.
            corr = avg(a[..., None]*x)
            features.append(corr / np.sqrt(energy*power)[..., None])
    return np.stack(features, -1)


def fit(x, y, ridge=.0003):
    if x.shape[:-1] != y.shape or x.shape[-1] != 40 or y.shape[-1] != 2:
        raise ValueError('incompatible training data')
    a, b = x.reshape(-1, 40).astype('d'), y.ravel().astype('d')
    if not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all() or ridge <= 0:
        raise ValueError('invalid observations')
    return np.linalg.solve(a.T@a + np.eye(40)*ridge*len(a), a.T@b).astype('f')


def warp(pic, delta):
    y, x = np.indices((512, 512), dtype='f')
    return cv2.remap(pic, x+delta[..., 0], y+delta[..., 1], cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def transport(obs, pic, coeff, gains=(1.,)):
    cam = camera_for(obs)
    if len(obs) != 64 or not cam.contains(obs, pic) or coeff.shape != (40,) or not np.isfinite(coeff).all():
        raise ValueError('requires a replayable candidate and fitted phase weights')
    d = cv2.resize(fields(pic) @ coeff, (512, 512), interpolation=cv2.INTER_CUBIC)
    length = np.linalg.norm(d, axis=-1, keepdims=True)
    for gain in gains:
        if not np.isfinite(gain):
            raise ValueError('non-finite step')
        step = gain*d / np.maximum(1., abs(gain)*length/3.)
        yield cam.project_smooth(obs, warp(pic, step))