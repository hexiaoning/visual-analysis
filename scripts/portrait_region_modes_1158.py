"""Condition fine contrast on local support across different eye and mouth hypotheses."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def support(stack):
    """Signed local cross-energy fraction. Opposing contours cancel."""
    mean = stack.mean(axis=0)
    energy = blur(np.mean(stack**2, axis=0), 3.)
    coherent = blur(mean**2, 3.)
    return mean, np.clip(coherent/(energy+1.), 0., 1.)


def bank(obs, grid):
    cam = camera_for(obs)
    if grid.shape != (15, 512, 512, 3) or grid.dtype != np.uint8:
        raise ValueError('expected five gaze rows and three mouth columns')
    base = np.stack([cam.project_smooth(obs, x) for x in grid])
    # Work on the interior. Smoothly taper the luminance update around both regions.
    v, u = np.indices((320, 384), dtype='f')
    def window(x, y, w, h):
        return np.exp(-.5*(((u-x)/w)**6+((v-y)/h)**6))
    mask = np.maximum(window(192, 105, 136, 56), window(192, 242, 91, 48))
    roi = np.s_[128:448, 64:448]
    gray = [cv2.cvtColor(x[roi], cv2.COLOR_BGR2GRAY).astype('f') for x in base]
    low = [blur(x, 5.) for x in gray]
    mid = [blur(x, 1.6) for x in gray]
    fine = np.subtract(gray, mid)
    band = np.subtract(mid, low)
    f, sf = support(fine)
    b, sb = support(band)
    yield from base
    for j, x in enumerate(base):
        # Keep each hypothesis's large structures. Mix unsupported texture toward
        # shared contours without copying the shape from any external portrait.
        change = (.72*(1-sf)*(f-fine[j]) + .40*(1-sb)*(b-band[j])
                  + .14*sf*f + .10*sb*b)
        pic = x.copy()
        pic[roi] = np.rint(x[roi]+(mask*change)[..., None]).clip(0, 255)
        yield cam.project_smooth(obs, pic)