"""Sample paired displacements around an observation for a hypothesized shutter."""
import cv2
import numpy as np


def taps(y, displacement):
    """Build sign-invariant channels in pixel units without a reference portrait."""
    v = np.asarray(displacement, dtype=float)
    if (y.ndim != 2 or y.dtype != np.float32 or min(y.shape) < 32
            or not np.isfinite(y).all() or v.shape != (2,)
            or not np.isfinite(v).all() or np.linalg.norm(v) > 48):
        raise ValueError("Expected a finite luma image and bounded x,y displacement")
    h, w = y.shape
    def shift(t):
        dx, dy = t*v
        return cv2.warpAffine(y, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    planes = [y, y-cv2.blur(y, (15, 15))]
    for t in (.25, .5, 1.):
        a, b = shift(t), shift(-t)
        planes.extend([y-.5*(a+b), .5*np.abs(a-b)])
    return np.stack(planes)


def replay(y, displacement):
    """Simulate a uniform, straight shutter on a reconstructed center view."""
    v = np.asarray(displacement, dtype=float)
    if (y.ndim != 2 or y.dtype != np.float32 or min(y.shape) < 32
            or not np.isfinite(y).all() or v.shape != (2,)
            or not np.isfinite(v).all() or np.linalg.norm(v) > 48):
        raise ValueError("Invalid shutter or luma")
    h, w = y.shape
    result = y.copy()
    for step in range(1, 7):
        dx, dy = step*v/12
        def sample(s):
            m = np.float32([[1, 0, s*dx], [0, 1, s*dy]])
            return cv2.warpAffine(y, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        result += sample(1)+sample(-1)
    return result/13.


def quality(observed, candidate, displacement):
    """Relative reduction of re-exposure error, not a probability."""
    if observed.shape != candidate.shape:
        raise ValueError("Mismatched observations")
    crop = np.s_[24:-24, 24:-24]
    def error(y):
        delta = (replay(y, displacement)-observed)[crop]
        if not delta.size:
            raise ValueError("Too small for a central crop")
        return float(np.mean(abs(delta)))
    before, after = error(observed), error(candidate)
    return (before-after)/(.5+before), after


def common_detail(observed, proposals):
    """Keep corrections supported across orientations, attenuating disagreement."""
    if (observed.shape != (512, 512, 3) or observed.dtype != np.uint8
            or proposals.shape != (6, 512, 512, 3) or proposals.dtype != np.uint8):
        raise ValueError("Expected a BGR8 observation and six oriented estimates")
    delta = np.stack([cv2.cvtColor(q.astype(np.float32)-observed, cv2.COLOR_BGR2GRAY)
                      for q in proposals])
    delta.sort(axis=0)
    mean = delta[1:-1].mean(0)
    spread = (delta[-2]-delta[1])*.5
    def pool(a):
        return cv2.boxFilter(a, -1, (11, 11))
    power = pool(mean*mean)
    weight = (power+1.)/(power+1.+2*pool(spread*spread))
    return np.rint(observed+(weight*mean)[..., None]).clip(0, 255).astype(np.uint8)
