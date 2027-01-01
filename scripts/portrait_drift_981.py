"""Use a second offline decoder pass to discount unstable generated bands."""
import cv2
import numpy as np

from portrait_camera_979 import pixels, blur
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def bands(x):
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
    levels = [gray]+[blur(gray, s) for s in (1., 2.5, 6., 14.)]
    return [a-b for a, b in zip(levels, levels[1:])]


def correct(source, first, second):
    """Compare undecayed prediction, extrapolation, and local shrinkage."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (source, first, second)):
        raise ValueError("Expected three aligned BGR8 crops")
    unchanged = source.astype('f')
    reverse = first.astype('f')
    adaptive = unchanged.copy()
    control = unchanged.copy()
    for j, (x, a, b) in enumerate(zip(*map(bands, (source, first, second)))):
        def energy(z):
            return blur(z*z, 3.+j*2)
        diff, drift = a-x, b-a
        budget = (1., .85, .65, .45)[j]*np.sqrt(energy(x)+.25)
        change = np.sqrt(energy(diff)+.01)
        stable = change/np.sqrt(change**2+4*energy(drift))
        # Subtract only the component of drift continuing in the same direction.
        projection = blur(drift*diff, 3.+j*2)/(energy(drift)+.25)
        reverse -= (np.clip(projection, 0., 1.)*drift)[..., None]
        amount = np.minimum(1., budget/change)*diff
        control += amount[..., None]
        adaptive += (stable*amount)[..., None]
    return np.stack([first, pixels(reverse), pixels(control), pixels(adaptive)])


def choose(source, pics, detect):
    bank = np.stack([source, *pics])
    feat = measured_features(bank, np.ones((512, 512), 'f'))
    fit = feat@feat[0]
    edge = [float(edge_strength(q)) for q in bank]
    different = distinct_views(bank, source)
    ids = []
    for j in (4, 3, 2, 1):
        if (fit[j] >= .55 and edge[j] >= edge[0] and
                all(different(j, k) for k in ids) and detect(bank[j])):
            ids.append(j)
    return dict(ids=ids, fit=fit.tolist(), edge=edge)


def candidates(source, decode, detect):
    first = decode(source)
    pics = correct(source, first, decode(first))
    return pics, choose(source, pics, detect)


def persistent_detail(base, first, second, radius):
    """Restore fine contours repeated by the decoder, leaving coarse brightness fixed."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Expected positive detail scale")

    def high(x):
        y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
        return y-blur(y, radius)

    a, b = high(first), high(second)
    match = 2.*blur(a*b, 4.)/(blur(a*a+b*b, 4.)+.5)
    change = np.maximum(match, 0.)*(a-high(base))
    return pixels(base.astype('f')+(change-blur(change, 2.*radius))[..., None])


def attenuation(pic, ratios):
    """Apply frozen high/mid gain corrections without changing the DC component."""
    gains = np.asarray(ratios, float)
    if gains.shape != (2,) or not np.isfinite(gains).all() or np.min(gains) <= 0:
        raise ValueError("Expected two positive RMS ratios")
    hi, mid = np.minimum(1., 1./gains)
    x = pic.astype('f')
    low = blur(x, 1.)
    return pixels(hi*x+(mid-hi)*low+(1.-mid)*blur(x, 2.5))