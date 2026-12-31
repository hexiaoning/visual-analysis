"""Sign-invariant temporal decomposition of rotated single-image predictions."""
import cv2
import numpy as np

from portrait_aperture_modes import endpoints
from portrait_shutter_detail import different
from portrait_signed_veto import signed_detail


def temporal_modes(predictions):
    """Factor the temporal covariance without assuming a shared time direction."""
    if (predictions.ndim != 4 or predictions.shape[1:] != (5, 512, 512)
            or not len(predictions) or not np.isfinite(predictions).all()):
        raise ValueError("Expected at least one aligned five-plane prediction")
    samples = predictions[:, 1:].astype('f')
    residual = (samples-samples.mean(1, keepdims=True)).reshape(-1, 512, 512)
    face = residual[:, 192:418, 128:384].reshape(len(residual), -1).astype('d')
    values, vectors = np.linalg.eigh(face@face.T/face.shape[1])
    modes = np.einsum('ik,ihw->khw', vectors[:, -3:][:, ::-1].astype('f'), residual)
    modes /= np.sqrt(len(residual))
    return modes, np.maximum(0., values[-3:][::-1]/len(residual))


def candidates(image, predictions):
    modes, energy = temporal_modes(predictions)
    mid = predictions[:, 0].mean(0)
    src = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    center = np.clip(np.rint(image+(mid-src)[..., None]), 0, 255).astype('uint8')
    bank = [center]
    for target in (2., 5.):
        for m, e in zip(modes, energy):
            bank.extend(endpoints(center, m*min(8., target/max(.01, np.sqrt(e)))))
    return np.stack(bank), energy


def visible_pair(a, b, center):
    return signed_detail(a, b, center) and different(a, b) and different(b, a)


def choose(pictures, support, stability):
    """Return the most stable visibly different pair or the predicted center."""
    scores = np.asarray([support, stability], float)
    if (len(pictures) != 13 or scores.shape != (2, 13) or
            not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1):
        raise ValueError("Expected a center and six scored pairs")
    quality = scores.prod(0)
    for k in sorted(range(1, 13, 2), key=lambda i: -min(quality[i:i+2])):
        if (min(scores[0, k:k+2]) >= .75 and min(quality[k:k+2]) >= .8*quality[0]
                and visible_pair(pictures[k], pictures[k+1], pictures[0])):
            return [k, k+1]
    return [0]
