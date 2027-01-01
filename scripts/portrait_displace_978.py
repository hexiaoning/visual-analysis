"""Compare four displaced predictions to a fixed independent anchor."""
import cv2
import numpy as np

from portrait_patch_972 import features, render, select
from portrait_contour_969 import screen_route
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_polyphase_976 import phase_average


def sampling_field(raw):
    if raw.ndim != 3 or raw.shape[0] != 7 or not np.isfinite(raw).all():
        raise ValueError("Expected seven finite maps")
    field = np.moveaxis(raw[5:], 0, -1).astype(np.float32)
    def smooth(x):
        return cv2.boxFilter(x, -1, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
    denom = smooth(np.ones(field.shape[:2], 'f'))[:, :, None]
    for _ in range(2):
        field = smooth(field)/denom
    return 6.*np.tanh(field)


def warp(source, raw):
    field = sampling_field(raw)
    if source.shape != (*field.shape[:2], 3) or source.dtype != np.uint8:
        raise ValueError("Mismatched BGR input")
    y, x = np.indices(field.shape[:2], dtype='f')
    outputs = []
    for z, t in zip(raw[1:5], (-1., -1/3, 1/3, 1.)):
        value = source.astype('f')+32.*np.tanh(z)[..., None]
        shifted = cv2.remap(value, x+t*field[..., 0], y+t*field[..., 1],
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        outputs.append(np.rint(shifted).clip(0, 255).astype(np.uint8))
    return np.stack(outputs), field


def candidates(source, models):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    anchor_net, net = models
    x = features(source)
    anchor = render(source, anchor_net([x])[0][0])[1]
    alternatives, field = warp(source, phase_average(net, x, channels=7))
    pics = np.stack([source, anchor, *alternatives])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    row = dict(guarded=False, fit=(feat@feat[0]).tolist(),
               edge=[float(edge_strength(q)) for q in pics],
               rms=float(np.sqrt(np.mean((alternatives.mean(0)-source)**2))))
    roi = field[180:407, 128:384]
    row['flow'] = np.percentile(np.linalg.norm(roi, axis=2), [50, 90, 99]).tolist()
    row['variation'] = float(np.sqrt(np.var(roi, axis=(0, 1)).sum()))
    row['ids'] = select(row, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, row