"""Pool-independent evidence from the observation and two aligned hypotheses."""
import cv2
import numpy as np


def bands(pic):
    if pic.shape == (512, 512, 3) and pic.dtype == np.uint8:
        pic = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    if pic.shape != (512, 512) or pic.dtype != np.uint8:
        raise ValueError("expected aligned BGR8 or grayscale")
    y = pic[152:440, 96:416].astype('f')
    layers = [y]+[cv2.GaussianBlur(y, (0, 0), s) for s in (1., 2.5, 6., 14.)]
    return np.stack([(a-b)[24:-24:2, 24:-24:2].reshape(-1)
                     for a, b in zip(layers, layers[1:])])


def signature(obs, a, b):
    """Separate common texture, observable disagreement and novel detail."""
    def dot(x, y):
        return (x*y).mean(1, dtype=float)
    def rms(x):
        return np.sqrt(dot(x, x)+.01)
    def cos(x, y):
        return dot(x, y)/(rms(x)*rms(y))
    mid = .5*(a+b)
    diff = .5*(a-b)
    features = [cos(mid, obs), cos(a, b), np.abs(cos(a, obs)-cos(b, obs)),
                cos(a-obs, b-obs), np.log(rms(mid)/rms(obs)), np.log(rms(diff)/rms(mid)),
                np.abs(cos(diff, obs)), np.abs(np.log(rms(a)/rms(b)))]
    return np.concatenate(features)


def train(x, labels, groups):
    x = np.asarray(x, float)
    y = np.asarray(labels)
    g = np.asarray(groups)
    if (x.shape != (len(y), 32) or y.ndim != 1 or g.shape != y.shape or
            not np.isfinite(x).all() or set(y) != {0, 1}):
        raise ValueError("expected finite pair features and both classes")
    # Each exposure has equal weight and balanced positive and negative mass.
    weights = np.empty(len(y))
    for group in np.unique(g):
        for label in (0, 1):
            take = (g == group) & (y == label)
            if not take.any():
                raise ValueError("incomplete exposure group")
            weights[take] = .5/take.sum()
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=weights)+.001)
    z = np.clip((x-center)/scale, -4, 4)
    w = np.linalg.solve((z.T*weights)@z+np.eye(32)*4., z.T@(weights*(2.*y-1)))
    return np.stack([center, scale, w])


def score(x, model):
    if model.shape != (3, 32) or not np.isfinite(model).all() or (model[1] <= 0).any():
        raise ValueError("invalid model")
    return np.clip((x-model[0])/model[1], -4, 4)@model[2]