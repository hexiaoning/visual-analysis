"""Correct low-frequency local appearance without averaging independent sharp details."""
import cv2
import numpy as np


def correct(condition, prediction, radius):
    """Retain sharp texture, trusting medium scales only along supported contours."""
    if (not 1. <= radius <= 12. or any(x.shape != (512, 512, 3) or x.dtype != np.uint8
                                      for x in (condition, prediction))):
        raise ValueError("Expected aligned BGR8 crops and a radius of 1 to 12")
    def smooth(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)
    def band(image):
        y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
        return smooth(y, 2.)-smooth(y, 9.)
    a, b = band(condition), band(prediction)
    # Locally regress observed contrast on generated contrast, rejecting inversion.
    alpha = np.clip(smooth(a*b, 8.)/(smooth(b*b, 8.)+4.), 0., 1.)
    delta = prediction.astype('f')-condition
    fine = smooth(delta, radius)
    broad = smooth(delta, 12.)
    out = prediction.astype('f')-fine+alpha[..., None]*(fine-broad)
    return np.rint(np.clip(out, 0., 255.)).astype('uint8')


def reference_differences(observation, frames, pairs):
    """Audit reference pairs after alignment. For evaluation only, never selection."""
    from portrait_scale_residual import describe, distinct_detail, unexplained
    from portrait_shutter_detail import different
    from portrait_spatial_conditions import registered

    if len(frames) != 4:
        raise ValueError("Expected four reference states")
    aligned = [registered(observation, x, x) for x in frames]
    ds = [describe(x, observation) for x in aligned]
    rows = []
    for u, v in pairs:
        if not 0 <= u < v < 4:
            raise ValueError("Expected increasing reference indices in [0, 3]")
        a, b = aligned[u], aligned[v]
        local = bool(distinct_detail(ds[u], ds[v]))
        visible = bool(different(a, b) and different(b, a))
        rows.append(dict(u=u, v=v, local=local, visible=visible, passed=local and visible,
                         levels=unexplained(ds[u], ds[v]).tolist()))
    return rows