"""Re-decode opposing eye and lip aperture hypotheses from a single thumbnail."""
import cv2
import numpy as np

from portrait_feature_fidelity_1051 import camera_for
from portrait_motion_posterior_1165 import Motion

PARTS = ((193, 237, 41, 20), (319, 237, 41, 20), (256, 370, 63, 25))


def aperture_map(base, sign):
    """Follow the local axis of the dark crease and vary distance from it smoothly."""
    if base.shape != (512, 512, 3) or base.dtype != np.uint8 or sign not in (-1, 1):
        raise ValueError('expected a 512px BGR8 portrait and an aperture direction')
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype('f')
    darkness = np.maximum(cv2.GaussianBlur(gray, (0, 0), 10.)
                          - cv2.GaussianBlur(gray, (0, 0), 2.), 0.)
    y, x = np.indices(gray.shape, dtype='f')
    step = np.zeros_like(y)
    for cx, cy, width, height in PARTS:
        u = (x-cx)/width
        v = (y-cy)/height
        weight = darkness*np.exp(-.5*(u**4 + (1.5*v)**2))
        den = cv2.GaussianBlur(weight.sum(0)[None], (0, 1), width*.45)
        num = cv2.GaussianBlur(((y-cy)*weight).sum(0)[None], (0, 1), width*.45)
        axis = np.clip(num/(den+2.), -height/2, height/2)
        dy = y-cy-axis
        step += -.56*sign*dy*np.exp(-.5*(u**4 + (dy/height)**2))
    # Integrate four small steps, preserving the order of rows in each column.
    out = y.copy()
    for _ in range(4):
        out += .25*cv2.remap(step, x, out, cv2.INTER_LINEAR)
    return np.stack([x, out], -1)


def proposals(obs, decode):
    cam = camera_for(obs)
    raw = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC)
    base = Motion(obs, decode(raw)).calibrated()
    yield base
    for sign in (-1, 1):
        coords = aperture_map(base, sign)
        guide = cv2.remap(base, coords, None, cv2.INTER_CUBIC)
        # Re-encode at an intermediate scale so the decoder can redraw the boundaries.
        guide = cv2.resize(guide, (128, 128), interpolation=cv2.INTER_AREA)
        guide = cv2.resize(guide, (512, 512), interpolation=cv2.INTER_CUBIC)
        candidate = decode(guide)
        yield Motion(obs, candidate).calibrated()


def stabilize(obs, pool):
    """Partially undo aperture expansion and localize each alternative to eyes and lips."""
    cam = camera_for(obs)
    if len(pool) != 3 or not all(cam.contains(obs, x) for x in pool):
        raise ValueError('expected three compatible proposals')
    base = pool[0]
    y, x = np.indices((512, 512), dtype='f')
    support = np.zeros_like(x)
    for cx, cy, width, height in PARTS:
        support = np.maximum(support, np.exp(-.5*(((x-cx)/(1.26*width))**6 +
                                                   ((y-cy)/(1.6*height))**6)))
    yield base
    for sign, pic in zip((-1, 1), pool[1:]):
        inverse = aperture_map(base, -sign)
        # Limit changes to the region that was actually edited. Pull both
        # directions slightly back, with extra correction for stretched teeth.
        amount = .25 + (.35 if sign > 0 else .12)*np.clip((y-315)/35, 0, 1)
        rows = y + amount*(inverse[..., 1]-y)
        draft = cv2.remap(pic, x, rows, cv2.INTER_CUBIC)
        delta = draft.astype('f') - base
        # Retain illumination from the original decoder pass.
        local = delta-cv2.GaussianBlur(delta, (0, 0), 7.)
        z = base+local*support[..., None]
        yield cam.project_smooth(obs, np.rint(z).clip(0, 255).astype('u1'))


def retain(obs, pool, quality, similarity, threshold, shape_threshold):
    """Keep a valid anchor, then screen alternatives in descending clarity order."""
    from portrait_contour_tolerance_1208 import contours, distance
    cam = camera_for(obs)
    if (len(pool) != 3 or np.shape(quality) != (3,) or np.shape(similarity) != (3, 3)
            or not np.isfinite(quality).all() or not np.isfinite(similarity).all()
            or not 0 < threshold < 1 or not 0 < shape_threshold < 1
            or not all(cam.contains(obs, x) for x in pool)):
        raise ValueError('invalid candidate set')
    fine = [contours(x) for x in pool]
    shape = [contours(x, shape=True) for x in pool]

    def different(i, j):
        d = distance(fine[i], fine[j])[[0, 1, 3]]
        s = distance(shape[i], shape[j])[[0, 1, 3]]
        return np.count_nonzero((d > threshold) & (s > shape_threshold)) >= 2

    selected = []
    for i in [0]+sorted((1, 2), key=lambda k: -quality[k]):
        if (quality[i] > 0 and similarity[0, i] >= .78
                and all(similarity[i, j] >= .78 and different(i, j) for j in selected)):
            selected.append(i)
    return selected