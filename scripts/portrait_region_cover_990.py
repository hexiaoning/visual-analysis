"""Transfer generated edges only within a local, observation-dependent change budget."""
import cv2
import numpy as np

from portrait_camera_979 import blur, pixels
from portrait_contour_969 import screen_route
from portrait_guided_prior_989 import select


def _gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR image")
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def _mean(x):
    return cv2.boxFilter(x, -1, (21, 21), borderType=cv2.BORDER_REFLECT_101)


def coherence(a, b):
    """Local gradient cosine with signed contrast and a floor for flat patches."""
    def field(y):
        smoothed = blur(y, 2.)
        return cv2.Sobel(smoothed, -1, 1, 0), cv2.Sobel(smoothed, -1, 0, 1)
    ax, ay = field(a)
    bx, by = field(b)
    scale = np.sqrt((_mean(ax*ax+ay*ay)+4.)*(_mean(bx*bx+by*by)+4.))
    return np.clip(_mean(ax*bx+ay*by)/scale, 0., 1.)


def transfer(clean, anchor, prior, other, *, generous=False):
    """Separate fine texture, intermediate contours and slow illumination."""
    x, a, p, q = map(_gray, (clean, anchor, prior, other))
    shared = coherence(p, q)
    source = coherence(p, x)
    predicted = coherence(p, a)
    # Two decoders can repeat a hallucination. Require independent input support.
    trust = np.sqrt(predicted*source)*(.45+.55*shared)
    trust = blur(trust, 2.)
    difference = np.zeros_like(a)
    lo_a, lo_p = a, p
    for sigma, cap in ((1.4, 1.1), (4., .8), (10., .5)):
        next_a, next_p = blur(a, sigma), blur(p, sigma)
        band = lo_a-next_a
        change = (lo_p-next_p)-band
        bound = cap*np.sqrt((_mean(band*band)+1.)/(_mean(change*change)+1.))
        strength = 1.75 if generous else .70
        amount = np.minimum(1., strength*np.minimum(trust, bound))
        difference += amount*change
        lo_a, lo_p = next_a, next_p
    # Large contrast differences in dark screen captures should not restore
    # the cast. Use only a small fraction of the prior's low-frequency color.
    color = anchor.astype('f')-a[..., None]
    tint = prior.astype('f')-p[..., None]
    return pixels((a+difference)[..., None]+color+.25*trust[..., None]*(tint-color))


def candidates(bank, detections):
    """Bank order: input, boundary prediction, two priors, two registered priors."""
    if bank.shape != (6, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError("Invalid prior bank")
    clean = screen_route(bank[0])[0]
    anchor = bank[1]
    images = [bank[0], anchor]
    for generous in (False, True):
        for i, j in ((4, 5), (5, 4)):
            images.append(transfer(clean, anchor, bank[i], bank[j], generous=generous))
    pictures = np.stack(images)
    scores = [float(detections(p)) for p in pictures[2:]]
    meta = select(clean, pictures, scores)
    return pictures, meta


def edge_retention(pic, prior):
    """Fraction of signed prior contrast retained at strong edges, per facial region."""
    def slopes(x):
        y = blur(_gray(x), 1.2)
        return np.stack([cv2.Sobel(y, -1, j, 1-j) for j in (0, 1)], axis=2)
    g, p = slopes(pic), slopes(prior)
    result = []
    for x, y, width in ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160)):
        a, b = [v[y:y+88, x:x+width] for v in (g, p)]
        power = (b*b).sum(2)
        take = power >= max(16., np.quantile(power, .90))
        result.append(float((a[take]*b[take]).sum()/max(1., power[take].sum())))
    return result


def focus(bank, priors, meta):
    """Select within each prior family, then suppress pairs that look alike.

    Indices 1..5 are the boundary predictor and four transfers.
    6..9 refer to the two raw and two aligned priors.
    """
    from portrait_retain_anchor import distinct_views
    if bank.shape != (6, 512, 512, 3) or priors.shape != (5, 512, 512, 3):
        raise ValueError("Expected aligned banks")
    options = []
    retained = {}
    for side in (0, 1):
        eligible = []
        for j in (2+side, 4+side):
            for offset, record in ((0, meta), (4, meta['baseline'])):
                if (record['detections'][j-2] < .32 or record['fit'][j] < .55
                        or record['edge'][j] < record['edge'][1]):
                    continue
                if not offset:
                    levels = edge_retention(bank[j], priors[3+side])
                    retained[j] = levels
                    if min(levels) < .8:
                        continue
                eligible.append((record['fit'][j], j+offset))
        if eligible:
            options.append(max(eligible))
    full = np.concatenate((bank, priors[1:]))
    different = distinct_views(full, bank[0])
    ids = []
    for _, j in sorted(options, reverse=True):
        if all(different(j, k) for k in ids):
            ids.append(j)
    return ids or [1], retained