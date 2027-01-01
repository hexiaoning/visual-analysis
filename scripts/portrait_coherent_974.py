"""Compare four coherent predictions to a fixed independent anchor."""
import numpy as np

from portrait_patch_972 import features, render, select
from portrait_contour_969 import screen_route
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength


def candidates(source, models):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    anchor_net, net = models
    x = features(source)
    anchor = render(source, anchor_net([x])[0][0])[1]
    alternatives = render(source, net([x])[0][0])[1:]
    pics = np.stack([source, anchor, *alternatives])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    row = dict(guarded=False, fit=(feat@feat[0]).tolist(),
               edge=[float(edge_strength(q)) for q in pics],
               rms=float(np.sqrt(np.mean((alternatives.mean(0)-source)**2))))
    row['ids'] = select(row, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, row