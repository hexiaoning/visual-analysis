"""Estimate distinct edge positions from local contrast in a single exposure."""
import cv2
import numpy as np


def _blur(x, scale):
    return cv2.GaussianBlur(x, (0, 0), scale)


def _gradient(x):
    return np.stack([cv2.Sobel(x, -1, dx, 1-dx, scale=.125)
                     for dx in (1, 0)], axis=2)


def proposals(image, scale):
    """Narrow edges and vary foreground occupancy on either side of the ridge."""
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8
            or not np.isfinite(scale) or not 1 <= scale <= 12):
        raise ValueError("Expected BGR8 512 crop and scale between 1 and 12")
    src = image.astype(np.float32)
    y = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    slope = _gradient(_blur(y, .5*scale))
    power = (slope*slope).sum(2)
    norm = np.sqrt(power+(2./scale)**2)
    normal = slope/norm[..., None]
    local = _blur(power, scale)
    # Derivative of log edge energy vanishes on the ridge. Compress toward it
    # without shifting a uniform ramp or extending endpoints into flat regions.
    dr = _gradient(local)/(local+(2./scale)**2)[..., None]
    shift = -scale*np.tanh(scale*(dr*normal).sum(2))
    grid = np.indices(y.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
    texture = y-_blur(y, .85)
    out = []
    for skew in (0., -.52, .52):
        flow = normal*(shift+scale*skew)[..., None]
        moved = cv2.remap(y, grid+flow, None, cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT_101)
        change = moved-y
        # Restore local exposure while keeping measured fine structure in place.
        dy = .68*(change-_blur(change, 2*scale))+.34*texture
        out.append(np.clip(np.rint(src+dy[..., None]), 0, 255).astype(np.uint8))
    return out


def choose(fit, different):
    """Start near the measured image, add only distinct alternative boundaries."""
    f = np.asarray(fit)
    if f.shape != (14,) or not np.isfinite(f).all():
        raise ValueError("Expected fourteen finite agreement scores")
    picks = []
    for k in (3, 0, 7, 8, 4, 5, 10, 11, 1, 2, 6, 9, 12, 13):
        if f[k] >= .75 and all(different(k, j) for j in picks):
            picks.append(k)
            if len(picks) == 2:
                break
    return picks


def inject_boundaries(image, priors):
    """Restore measured mid-frequency edges without cancelling generated shading."""
    if (image.shape != (512, 512, 3) or image.dtype != np.uint8
            or priors.shape != (6, 512, 512, 3) or priors.dtype != np.uint8):
        raise ValueError("Expected one observation and six generated views")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    detail = _blur(y, .8)-_blur(y, 4.)
    return np.stack([np.rint(p+w*detail[..., None]).clip(0, 255).astype(np.uint8)
                     for w in (0., .25, .5, .75, 1.) for p in priors])


def select_generated(fit, sharp, different):
    """Prefer minimal intervention. The last score belongs to the observation."""
    scores = np.asarray([fit, sharp])
    if scores.shape != (2, 31) or not np.isfinite(scores).all():
        raise ValueError("Expected 30 candidates and one observation")
    ids = []
    for k in sorted(range(30), key=lambda j: (j//6, -fit[j]*sharp[j])):
        if fit[k] < .75 or sharp[k] < sharp[-1]*.95:
            continue
        if all(k % 6 != j % 6 and different(k, j) for j in ids):
            ids.append(k)
        if len(ids) == 2:
            break
    return ids
