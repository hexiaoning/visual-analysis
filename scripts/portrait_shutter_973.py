"""Single-input paired shutter estimates using two OpenVINO networks."""
import cv2
import numpy as np

from portrait_patch_972 import features, render, select
from portrait_contour_969 import screen_route
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength


def motion_input(source):
    gray = np.rint(source.astype('f')@np.float32([.114, .587, .299]))
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return ((small-cv2.blur(small, (15, 15)))/16.)[None, None]


def variants(source, anchor, motion):
    if motion.shape != (5, 256, 256) or not np.isfinite(motion).all():
        raise ValueError("Expected a common correction and two endpoint pairs")
    residual = 40.*np.tanh(motion)
    base = anchor.astype('f')
    displacement = cv2.cvtColor(source.astype('f')-base, cv2.COLOR_BGR2GRAY)
    outputs = []
    for endpoint in residual[1:]:
        shift = cv2.resize(residual[0]+endpoint, (512, 512), interpolation=cv2.INTER_CUBIC)
        # Move the coarser structures while retaining the first network's fine detail.
        change = cv2.GaussianBlur(shift+displacement, (0, 0), 1.4)
        change -= cv2.GaussianBlur(change, (0, 0), 14.)
        outputs.append(np.rint(base+change[..., None]).clip(0, 255).astype(np.uint8))
    return np.stack(outputs)


def candidates(source, models):
    clean, energy, screen = screen_route(source)
    if screen:
        return np.stack([source, clean]), dict(ids=[1], periodic=energy, guarded=True)
    net, temporal = models
    anchor = render(source, net([features(source)])[0][0])[1]
    views = variants(source, anchor, temporal([motion_input(source)])[0][0])
    pics = np.stack([source, anchor, *views])
    feat = measured_features(pics, np.ones((512, 512), 'f'))
    row = dict(guarded=False, fit=(feat@feat[0]).tolist(),
               edge=[float(edge_strength(q)) for q in pics],
               rms=float(np.sqrt(np.mean((views.mean(0)-source)**2))))
    row['ids'] = select(row, (1, 2, 3, 4, 5), distinct_views(pics, source))
    return pics, row