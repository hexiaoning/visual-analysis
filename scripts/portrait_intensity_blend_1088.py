"""Blend independent full-resolution intensity hypotheses within supported regions."""
import cv2
import numpy as np


def blend(center, planes, valid):
    if center.shape != (512, 512, 3) or center.dtype != np.uint8:
        raise ValueError("expected aligned BGR8")
    if planes.shape != (4, 512, 512) or not np.isfinite(planes).all():
        raise ValueError("expected four finite predictions")
    y, x = np.indices(valid.shape, dtype='f')
    alpha = np.zeros_like(y)
    for u, v, w in ((192, 236, 72), (320, 236, 72), (256, 312, 72), (256, 374, 90)):
        r = ((x-u)/w)**2+((y-v)/54)**2
        alpha = np.maximum(alpha, np.clip(1.6-r, 0., 1.))
    alpha *= np.clip(cv2.distanceTransform((valid >= .999).astype('uint8'),
                                          cv2.DIST_L2, 5)/12., 0., 1.)
    base = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f')
    output = [center]
    for amount in (1., .5):
        for plane in planes:
            delta = (plane.astype('f')-base)*amount
            delta -= cv2.GaussianBlur(delta, (0, 0), 16.)
            out = center+(delta*alpha)[..., None]
            output.append(np.clip(np.rint(out), 0, 255).astype('uint8'))
    return np.stack(output)


def prefer_blend(screen):
    """Prefer a supported partial correction only for a single-result decision."""
    if len(screen["rows"]) != 9:
        raise ValueError("expected center and two groups of four")
    if len(screen["ids"]) != 1:
        return list(screen["ids"])
    from portrait_transfer_test_1079 import subset
    return subset(screen, range(5, 9)) or list(screen["ids"])