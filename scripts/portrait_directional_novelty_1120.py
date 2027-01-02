"""Test whether separate facial structures survive directional smoothing.

This research selector has no access to the sharp photograph. It compares
candidate changes to controls made from each proposal before selection.
"""
import cv2
import numpy as np

from portrait_scale_residual import REGIONS
from portrait_strip_camera_1119 import observe, project
from portrait_shape_veto_1043 import layout, distance
from portrait_exposure_replay_1038 import screen, choose
from portrait_display_probes_1115 import clarity, periodicity


def contours(image):
    """Signed edges in four regions. Reduce sensitivity to contrast and grain."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("expected aligned BGR8 image")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    result = []
    for u, v in REGIONS:
        patch = y[v-48:v+48, u-64:u+64]
        levels = []
        for sx, sy in [(2., 4.), (4., 2.), (4., 5.)]:
            p = cv2.GaussianBlur(patch, (0, 0), sx, sigmaY=sy)
            g = np.stack([cv2.Sobel(p, cv2.CV_32F, dx, dy, scale=.125)
                          for dx, dy in [(1, 0), (0, 1)]], -1)
            g = cv2.resize(g, (32, 24), interpolation=cv2.INTER_AREA)[3:-3, 3:-3]
            levels.append(g / np.sqrt((g*g).sum()+64.))
        result.append(levels)
    return np.asarray(result)


def separation(a, b):
    # Require a coherent change at every scale in at least two facial regions.
    if a.shape != (4, 3, 18, 26, 2) or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("bad contour descriptor")
    errors = np.sqrt(((a-b)**2).sum(axis=(2, 3, 4))).min(axis=1)
    return float(np.sort(errors)[-2])


def controls(pic):
    for sigma, amount in [(1.4, .9), (2.3, -.55)]:
        yield cv2.addWeighted(pic, 1.+amount, cv2.GaussianBlur(pic, (0, 0), sigma), -amount, 0.)
    yield cv2.imdecode(cv2.imencode('.jpg', pic, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 1)
    yield cv2.warpAffine(pic, np.float32([[1, 0, .6], [0, 1, -.6]]), (512, 512),
                         borderMode=cv2.BORDER_REFLECT101)


def radius(pic):
    center = contours(pic)
    return max(separation(center, contours(x)) for x in controls(pic))


def candidates(obs, priors):
    """Use the exact camera when specified. Keep the field route separate."""
    if priors.shape != (5, 512, 512, 3) or priors.dtype != np.uint8:
        raise ValueError("expected input and four aligned proposals")
    if obs.dtype != np.uint8 or obs.shape not in ((128, 32, 3), (512, 512, 3)):
        raise ValueError("unknown observation")
    if obs.shape == priors[0].shape:
        # Unknown camera, no projection claim. Transfer only wide color structure.
        def low(x):
            return cv2.GaussianBlur(x.astype('f'), (0, 0), 10.)
        guide = low(priors[0])
        return np.stack([np.clip(np.rint(q + .7*(guide-low(q))), 0, 255).astype('uint8')
                         for q in priors[1:]])
    if not np.array_equal(observe(priors[0]), obs):
        raise ValueError("guide does not match observation")
    out = [project(obs, p) for p in priors[1:]]
    # Opposing hypotheses for the horizontal phase of eye and mouth contours.
    y, x = np.indices((512, 512), dtype='f')
    mask = np.exp(-.5*(((x-256)/135)**6 + ((y-295)/118)**6))
    dx = 4.*mask*np.tanh((y-295)/24.)
    for donor in priors[1::2]:
        for sign in (-1, 1):
            shifted = cv2.remap(donor, x+sign*dx, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
            out.append(project(obs, shifted))
    return np.stack(out)


def select(guide, frames, cal, detect, floor):
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("invalid control threshold")
    result = screen(guide, frames, cal, detect)
    scores = []
    for pic, row in zip(frames, result['rows']):
        row.update(clarity=clarity(pic, cal), periodicity=periodicity(pic), radius=radius(pic))
        ok = (row['clear'] and row['detector'] >= .32 and row['periodicity'] <= .05
              and min(row['eye'], row['train']) >= .55)
        scores.append(row['eye'] + row['train'] + .1*row['detector'] if ok else None)
    old = [layout(p) for p in frames]
    new = [contours(p) for p in frames]
    links, legacy, diagnostics = [], [], []
    for i, j in result['links']:
        bound = max(floor, result['rows'][i]['radius'], result['rows'][j]['radius'])
        delta = separation(new[i], new[j])
        coarse = distance(old[i], old[j])
        if coarse > .16:
            legacy.append((i, j))
        if delta > bound:
            links.append((i, j))
        diagnostics.append(dict(pair=[i, j], coarse=coarse, delta=delta, bound=bound))
    result.update(legacy=choose(scores, legacy), ids=choose(scores, links),
                  directional=links, edges=diagnostics, scores=scores)
    return result


def coherence(pic):
    """Local edge orientation consistency at the eyes, nose and mouth."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("expected aligned BGR8 image")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    scores = []
    for u, v in REGIONS:
        patch = y[v-40:v+40, u-56:u+56]
        levels = []
        for sigma in (.8, 1.6):
            p = cv2.GaussianBlur(patch, (0, 0), sigma)
            dx, dy = [cv2.Sobel(p, -1, k, 1-k, scale=.125) for k in (0, 1)]
            # Dominant versus total local gradient energy, pooled before division.
            tensor = np.stack([dx*dx-dy*dy, 2*dx*dy, dx*dx+dy*dy], -1)
            a, b, mass = cv2.split(cv2.GaussianBlur(tensor, (0, 0), 5.))
            levels.append(np.hypot(a, b).sum() / (mass.sum()+1.))
        scores.append(np.mean(levels))
    return float(np.median(scores))


def guarded(result, frames, minimum):
    if not np.isfinite(minimum) or not 0 <= minimum <= 1 or len(result['scores']) != len(frames):
        raise ValueError("invalid calibration or candidate count")
    quality = [coherence(pic) for pic in frames]
    scores = [s if q >= minimum else None for q, s in zip(quality, result['scores'])]
    return dict(coherence=quality, ids=choose(scores, result['directional']))


def independent(result, quality, minimum, families):
    """Do not count a rewarped donor as another independent appearance."""
    if not np.isfinite(minimum) or not 0 <= minimum <= 1:
        raise ValueError("invalid quality floor")
    scores = result['scores']
    if len(quality) != len(scores) or len(families) != len(scores) or not np.isfinite(quality).all():
        raise ValueError("one source and quality measurement required per proposal")
    valid = [s if q >= minimum else None for q, s in zip(quality, scores)]
    edges = [(a, b) for a, b in result['directional'] if families[a] != families[b]]
    return choose(valid, edges)


def consensus(obs, priors):
    """Preserve each donor's shape but damp unsupported fine edges."""
    if priors.shape != (5, 512, 512, 3) or priors.dtype != np.uint8:
        raise ValueError("invalid priors")
    if not np.array_equal(observe(priors[0]), obs):
        raise ValueError("invalid guide")
    a, b = priors[1:3].mean(axis=0, dtype='f'), priors[3:].mean(axis=0, dtype='f')
    center = (a + b)*.5
    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s)
    # Preserve detail shared by the models and by the observed vertical samples.
    raw = priors[0].astype('f')
    vertical = raw - cv2.GaussianBlur(raw, (1, 11), 0., sigmaY=1.3)
    result = []
    for donor in [a, b]:
        shape = blur(donor-center, 2.)
        for amount in (0., 1.25):
            result.append(project(obs, center + shape + amount*vertical))
    return np.stack(result)