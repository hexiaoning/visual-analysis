"""Test learned motion hypotheses by re-exposing a sharp single-view prediction."""
import cv2
import numpy as np


_GRID = np.stack(np.meshgrid(np.arange(512), np.arange(512)), -1).astype('f')
_FACE = np.s_[180:408, 128:384]


def _gray(x):
    if x.shape != (512, 512, 3) or x.dtype != np.uint8:
        raise ValueError("Expected BGR8 portrait")
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')


def _four(x, flow):
    return [cv2.remap(x, _GRID+t*flow, None, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT_101)
            for t in (-1., -1/3, 1/3, 1.)]


def solve(observation, anchor, field, *, steps=2):
    """Rank before refinement, then back-project residuals in center coordinates.

    A symmetric inverse warp approximates the transpose for slowly varying
    fields. The output is not constrained to have exactly zero residual.
    """
    x, prior = _gray(observation), _gray(anchor)
    if (field.shape != (8, 8, 2) or not np.isfinite(field).all()
            or np.max(abs(field)) > 16 or type(steps) is not int or not 0 <= steps <= 8):
        raise ValueError("Expected bounded motion and iteration count")
    flow = cv2.resize(field.astype('f'), (512, 512))
    sharp = prior.copy()
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), .8)
    for step in range(steps+1):
        residual = x - .25*sum(_four(sharp, flow))
        if step == 0:
            cost = float(np.mean(abs(residual[_FACE])))
        if step == steps:
            break
        correction = .25*sum(_four(smooth(residual), flow))
        sharp = prior + (.60*(sharp-prior)+.85*correction).clip(-24., 24.)
    # Leave color in the anchor's coordinates until the final warp.
    adjusted = np.rint(anchor+(sharp-prior)[..., None]).clip(0, 255).astype('uint8')
    frames = _four(adjusted, flow)
    error = float(np.mean(abs(x-_gray(np.rint(sum(q.astype('f') for q in frames)*.25)
                                        .astype('uint8')))[_FACE]))
    return cost, error, adjusted, frames


def select(scores, fit, different):
    """Reserve the anchor unless an entire pair passes the fit and difference gates."""
    scores, fit = np.asarray(scores), np.asarray(fit)
    if (scores.ndim != 1 or not len(scores) or fit.shape != (2*len(scores)+1,)
            or not np.isfinite(scores).all() or not np.isfinite(fit).all()
            or (scores < 0).any() or (fit < 0).any() or (fit > 1).any()):
        raise ValueError("Invalid hypothesis costs or similarities")
    for j in np.argsort(scores, kind='stable'):
        a = 2*int(j)
        if min(fit[a:a+2]) >= .75 and different(a, a+1):
            return [a, a+1]
    return [len(fit)-1] if fit[-1] >= .75 else []


def face_preview(observation, guide):
    """Illustrative high-detail rendering, excluded from automatic selection.

    Keep the guide's face gradients, correct slow color changes and feather
    into the observed surroundings. Very dark regions get a partial lift.
    """
    x, y = _gray(observation), _gray(guide)
    u, v = _GRID.transpose(2, 0, 1)
    radius = ((u-256)/173)**2 + ((v-291)/197)**2
    alpha = np.clip((1.18-radius)/.52, 0., 1.)
    alpha = (alpha*alpha*(3.-2.*alpha))[..., None]
    low = lambda im: cv2.GaussianBlur(im, (0, 0), 15.)
    obs = observation.astype('f')
    gen = guide.astype('f')
    shadow = float(np.clip((70.-np.median(x[200:390, 144:368]))/40., 0., 1.))
    # Correct overall color without imprinting the grid or a second set of edges.
    tint = low(obs-gen)
    tint -= low((x-y))[..., None]
    bias = np.clip(np.median((x-y)[200:390, 144:368]), -40., 40.)
    portrait = gen + .65*(1.-shadow)*tint + (1.-.55*shadow)*bias
    return np.rint(obs+alpha*(portrait-obs)).clip(0, 255).astype('uint8')
