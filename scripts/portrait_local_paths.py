"""Assemble full-face hypotheses along low-disagreement paths of one input."""
from itertools import combinations

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shutter_detail import different


def _path(cost, bend):
    """Minimum horizontal path with a bounded one-pixel vertical step."""
    if (not isinstance(cost, np.ndarray) or cost.ndim != 2 or not cost.size or
            not np.isfinite(cost).all() or not np.isfinite(bend) or bend < 0):
        raise ValueError("Invalid seam cost")
    h, w = cost.shape
    costs = cost.astype(np.float64).T
    back = np.empty((w, h), np.int32)
    prev = costs[0]
    work = np.full((3, h), np.inf)
    for x in range(1, w):
        work[0] = prev
        work[1, 1:] = prev[:-1]+bend
        work[2, :-1] = prev[1:]+bend
        step = work.argmin(axis=0)
        back[x] = (step == 2).astype(np.int32)-(step == 1)
        prev = costs[x]+work.min(axis=0)
    path = np.empty(w, np.int32)
    path[-1] = prev.argmin()
    for x in range(w-1, 0, -1):
        path[x-1] = path[x]+back[x, path[x]]
    return path


def boundary(first, second):
    """Keep the eye pair together while avoiding contradictory edges below it."""
    if not all(isinstance(p, np.ndarray) and p.dtype == np.uint8 and
               p.shape == (512, 512, 3) for p in (first, second)):
        raise ValueError("Expected two aligned 512px BGR8 views")
    start, stop = 252, 321
    a, b = [cv2.cvtColor(pic[244:329], cv2.COLOR_BGR2GRAY).astype('f')
            for pic in (first, second)]
    x = np.arange(512)-255.5
    # Allow the path to dip below the lower rims but anchor it on the nose bridge.
    depth = np.clip((np.abs(x)-9.)/46., 0., 1.)
    center = 261.+37.*depth
    gap = a-b
    def strength(p):
        dx = cv2.Sobel(p, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(p, cv2.CV_32F, 0, 1)
        return cv2.magnitude(dx, dy)*.125
    edges = np.maximum(strength(a), strength(b))
    error = np.abs(gap)+strength(gap)+.72*edges
    energy = cv2.GaussianBlur(error, (0, 0), 2.)[start-244:stop-244]
    cost = energy+.010*(np.arange(start, stop)[:, None]-center)**2
    return _path(cost, 1.25)+start


def _compose(upper, lower, seam):
    start, end = 240, 336
    out = lower.copy()
    out[:start] = upper[:start]
    u = np.clip(.5+(seam[None]-np.arange(start, end)[:, None])/12., 0., 1.).astype('f')
    alpha = (u*u*(3.-2.*u))[..., None]
    out[start:end] = np.uint8(np.rint(alpha*upper[start:end]+(1.-alpha)*lower[start:end]))
    return out


def join(raw, upper, lower, seam):
    """Restore the measured area averages only within the seam's block rows."""
    camera = BlockMeanCamera(16)
    if (raw.shape != (32, 32, 3) or not camera.contains(raw, upper)
            or not camera.contains(raw, lower)):
        raise ValueError("Expected two preimages of one 32px observation")
    if (not isinstance(seam, np.ndarray) or seam.shape != (512,) or not np.issubdtype(seam.dtype, np.integer)
            or seam.min() < 252 or seam.max() > 320 or np.max(np.abs(np.diff(seam.astype('i')))) > 1):
        raise ValueError("Invalid seam")
    out = _compose(upper, lower, seam)
    out[240:336] = camera.project_smooth(raw[15:21], out[240:336])
    if not camera.contains(raw, out):
        raise ArithmeticError("Recombined view failed exact replay")
    return out


def supplement(raw, records):
    """Keep previously displayed candidates intact. Reject shifted near-duplicates."""
    camera = BlockMeanCamera(16)
    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected a 32px BGR8 area observation")
    records = list(records)
    if not 1 <= len(records) <= 3 or len({i for i, _ in records}) != len(records):
        raise ValueError("Expected one to three unique input views")
    if not all(camera.contains(raw, p) for _, p in records):
        raise ValueError("A view does not explain this input")
    shown = [((i, i), pic) for i, pic in records]
    for (a, p), (b, q) in combinations(records, 2):
        seam = boundary(p, q)
        for name, upper, lower in [((a, b), p, q), ((b, a), q, p)]:
            pic = join(raw, upper, lower, seam)
            if all(different(old, pic) and different(pic, old) for _, old in shown):
                shown.append((name, pic))
    return shown



def predict(raw, velocity, detail, decode):
    """Return ((upper index, lower index), image) for each retained candidate."""
    import portrait_haar_flow as haar

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3):
        raise ValueError("Expected one 32px area observation")
    return supplement(raw, [(i, p) for i, p, _ in haar.predict(raw, velocity, detail, decode)])


def unmatched_edge(first, second, seam):
    """Reject a screen splice if it cuts a strong line missing on the other side."""
    def edges(p):
        gray = cv2.cvtColor(p[232:342], cv2.COLOR_BGR2GRAY)
        return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.), 28, 70)

    a, b = edges(first), edges(second)
    for source, target in ((a, b), (b, a)):
        # Allow nearby edges in the other view for minor alignment errors.
        y, x = np.nonzero(source & ~cv2.dilate(target, np.ones((9, 9), np.uint8)))
        cross = (np.abs(y+232-seam[x]) <= 2) & (x > 116) & (x < 396)
        if cross.any():
            return True
    return False


def screen_supplement(raw, records, infer):
    """Recheck mixed captures under the screen model, without claiming exact replay."""
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check

    _check(raw)
    p = glare.degrid(raw)
    selected = list(records)
    for (a, first, *_), (b, second, *_) in combinations(list(selected), 2):
        seam = boundary(first, second)
        if unmatched_edge(first, second, seam):
            continue
        for name, upper, lower in [(f'{a}/{b}', first, second), (f'{b}/{a}', second, first)]:
            # Retain the lower donor's lighting across the join.
            offset = cv2.GaussianBlur(upper.astype('f')-lower, (0, 0), 16.)
            adjusted = np.rint(np.clip(upper-offset, 0., 255.)).astype('u1')
            pic = _compose(adjusted, lower, seam)
            q, replay = glare.score(p, pic)
            if not glare.plausible(q):
                continue
            events = [glare.distinct(old[1], pic, infer) for old in selected]
            if all(events):
                selected.append((name, pic, dict(q, differences=events), replay))
    return selected


def screen_predict(raw, velocity, detail, decode, infer):
    import portrait_haar_flow as haar

    return screen_supplement(raw, haar.screen_predict(raw, velocity, detail, decode, infer), infer)
