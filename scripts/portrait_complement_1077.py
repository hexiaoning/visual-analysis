"""Fuse motion-conditioned evidence with texture-calibrated face hypotheses."""
import cv2
import numpy as np

from portrait_band_reliability_1075 import bands, features


def fuse(raw, endpoint, prior, model):
    """Retain the observed power estimate while changing the measured phase."""
    if (model.shape != (25, 6) or not np.isfinite(model).all() or
            any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (raw, endpoint, prior))):
        raise ValueError("expected calibrated 512px BGR inputs")

    def mean(x):
        return cv2.boxFilter(x, -1, (33, 33))

    obs, local, generated = [bands(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
                             for x in (raw, endpoint, prior)]
    predicted = features(obs)@model
    # Keep coarse shape from the endpoint. Replace only the supported bands.
    change = np.zeros_like(obs[0])
    a, b = local[2], generated[2]
    similarity = mean(a*b)/np.sqrt((mean(a*a)+.04)*(mean(b*b)+.04))
    fraction = .65*np.clip(similarity, 0., 1.)
    for k in range(3):
        x, y = local[k], generated[k]
        rms = np.sqrt(np.maximum(0., np.exp(predicted[..., 2*k].clip(-4, 7))-.04))
        target = cv2.resize(rms, (512, 512), interpolation=cv2.INTER_LINEAR)
        energy = mean(x*x)+.04
        covariance = mean(x*y)
        residual = y-x*covariance/energy
        # Give the prior more freedom where medium-scale structure agrees.
        measured = x*np.minimum(2.2, target*np.sqrt(1-fraction**2)/np.sqrt(energy))
        extra = residual*np.minimum(1.25, fraction*target/np.sqrt(mean(residual*residual)+.04))
        change += measured+extra-x
    return np.clip(np.rint(endpoint+change[..., None]), 0, 255).astype('uint8')