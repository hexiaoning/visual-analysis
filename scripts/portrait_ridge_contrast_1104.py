"""Inject directional contrasts predicted by the local ridge network."""
import cv2
import numpy as np


def generate(raw, pred, valid):
    if (raw.shape != (512, 512, 3) or raw.dtype != np.uint8
            or pred.shape != (4, 512, 512) or not np.isfinite(pred).all()
            or valid.shape != (512, 512) or not np.isfinite(valid).all()):
        raise ValueError("expected aligned BGR8 and four finite predictions")
    y = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    def blur(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)
    # Remove global brightness bias and retain native high frequencies.
    delta = pred.astype('f').mean(0)-y
    center = y+.5*(blur(delta, 1.4)-blur(delta, 12.))
    spread = (pred[0]-pred[3]).astype('f')*.5
    spread = blur(spread, .85)-blur(spread, 10.)
    v, u = np.indices(y.shape, dtype='f')
    mask = np.clip(2.-((u-256)/156.)**2-((v-280)/149.)**2, 0., 1.)
    mask *= np.minimum(1., cv2.distanceTransform((valid >= .999).astype('uint8'),
                                                 cv2.DIST_L2, 5)/20.)
    # A moving transition makes one side brighten as the other darkens.
    dx, dy = [cv2.Sobel(blur(y, 3.), -1, i, 1-i, scale=.125) for i in (1, 0)]
    norm = np.sqrt(dx*dx+dy*dy+.2)
    result = []
    for axis in (1., np.tanh((v-279)/14.), dx/norm, dy/norm):
        shift = np.clip(4.*axis*spread, -24., 24.)
        for sign in (-1, 1):
            target = center+sign*shift
            target += .85*(target-blur(target, 1.4))
            value = (np.clip(target-y, -32., 32.)*mask)[..., None]
            result.append(np.clip(np.rint(raw+value), 0, 255).astype('uint8'))
    return np.stack(result)