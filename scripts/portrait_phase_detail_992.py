"""Rebuild steep transitions around the observation's local midtones."""
import cv2
import numpy as np

from portrait_camera_979 import screen_route
from portrait_elastic_991 import fit
from portrait_guided_prior_989 import select


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def transition(y, hint, radius, weight):
    """Generate a bounded step, with a local midpoint displaced by the prior."""
    a = blur(y, radius*.33)-blur(y, radius)
    b = blur(hint, radius*.33)-blur(hint, radius)
    scale = np.sqrt(blur(a*a, radius)+4.)
    ref = np.sqrt(blur(b*b, radius)+4.)
    agree = np.clip(blur(a*b, radius)/(scale*ref), 0., 1.)
    q = a/scale
    delta = np.clip(b/ref-q, -1.5, 1.5)
    u = q+weight*(.25+.75*agree)*delta
    # Flat observations should not acquire boundaries from a confident prior.
    amplitude = np.minimum(22., scale-2.)
    return amplitude*(np.tanh(2.4*u)-.48*np.tanh(q))


def rebuild(anchor, prior, weight):
    if (any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (anchor, prior))
            or not 0. <= weight <= 1.):
        raise ValueError("Expected two aligned BGR8 faces and a unit prior weight")
    y, hint = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (anchor, prior)]
    ridge = transition(y, hint, 5., weight)+.65*transition(y, hint, 2., weight)
    detail = hint-blur(hint, 3.)
    gain = np.sqrt((blur((y-blur(y, 3.))**2, 5.)+.01)/(blur(detail**2, 5.)+4.))
    # Bound proposed changes locally, retaining source chroma and illumination.
    d = ridge-blur(ridge, 3.)+weight*np.minimum(gain, 1.)*detail
    return np.rint(anchor.astype('f')+np.clip(d, -26., 26.)[..., None]).clip(0, 255).astype('uint8')


def candidates(bank, detect):
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Expected input, anchor and four priors")
    clean = screen_route(bank[0])[0]
    hints = [fit(clean, bank[1], p)[0][-1] for p in bank[2:4]]
    proposals = [rebuild(bank[1], p, w) for w in (.18, .82) for p in hints]
    pics = np.stack([*bank[:2], *proposals])
    return pics, select(clean, pics, [float(detect(q)) for q in proposals])


def guide_prior(anchor, prior):
    """Preserve the generated face while steering broad boundaries toward the input."""
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (anchor, prior)):
        raise ValueError("Expected aligned BGR8 faces")
    y, hint = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (anchor, prior)]
    # Local contrast normalization keeps dark skin and bright reflections from clipping.
    a, b = [blur(x, 2.)-blur(x, 10.) for x in (y, hint)]
    aa, bb = [blur(x*x, 7.)+4. for x in (a, b)]
    match = np.clip(blur(a*b, 7.)/np.sqrt(aa*bb), 0., 1.)
    corr = a*np.clip(np.sqrt(bb/aa), .55, 1.75)-b
    ridge = transition(y, hint, 5., .5)
    delta = (.2+.38*match)*corr+.55*match*(ridge-blur(ridge, 4.))
    return np.rint(prior.astype('f')+np.clip(delta, -18., 18.)[..., None]).clip(0, 255).astype('uint8')