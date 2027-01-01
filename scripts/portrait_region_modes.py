"""Compose four local appearance hypotheses with a common luminance anchor."""
from itertools import permutations

import cv2
import numpy as np


def compose(maps):
    """Decorrelate regional choices while keeping each mode's marginal weight."""
    if maps.shape != (5, 512, 512) or not np.isfinite(maps).all():
        raise ValueError("Expected five finite 512px luminance maps")
    center = maps[0].astype('f')
    delta = maps[1:].astype('f')-center
    delta -= delta.mean(0)
    band = np.stack([cv2.GaussianBlur(z, (0, 0), 1.) -
                     cv2.GaussianBlur(z, (0, 0), 6.) for z in delta])
    yy, xx = np.indices(center.shape, dtype='f')
    total = np.zeros_like(center)
    mixed = np.zeros_like(delta)
    distances = np.zeros((4, 4))
    pairs = np.triu_indices(4, 1)
    orders = []
    for x, y, w, h in ((192, 236, 54, 36), (320, 236, 54, 36),
                       (256, 306, 42, 36), (256, 374, 70, 38)):
        mask = np.exp(-.5*(((xx-x)/w)**2+((yy-y)/h)**2))
        patch = (band[:, ::4, ::4]*np.sqrt(mask[::4, ::4])).reshape(4, -1)
        gram = patch @ patch.T
        diag = gram.diagonal()
        d = (diag[:, None]+diag[None, :]-2*gram).clip(0)
        d /= max(1., d.max())
        # Assign the regional modes to improve the least-separated pair first.
        def separation(order):
            return tuple(sorted((distances+d[np.ix_(order, order)])[pairs]))
        order = max(permutations(range(4)), key=separation)
        orders.append(order)
        distances += d[np.ix_(order, order)]
        mixed += mask*delta[list(order)]
        total += mask
    # Fade back to the shared anchor where no region has support.
    mixed /= np.maximum(.25, total)
    return center+mixed, orders
