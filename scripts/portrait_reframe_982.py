"""Decode several plausible face alignments and undo their sampling transforms."""
from itertools import combinations

import cv2
import numpy as np

from portrait_camera_979 import ROI, blur, pixels
from portrait_contour_969 import screen_route
from portrait_drift_981 import attenuation
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def shadows(source):
    """Lift local dark areas while retaining the sign of local contrast."""
    x = source.astype('f')
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    low = blur(y, 18.)
    lifted = 255.*np.power(y/255., .52)
    weight = np.clip((130.-low)/85., 0., 1.)[..., None]
    corrected = lifted[..., None]+.35*(x-y[..., None])
    return pixels(x+weight*(corrected-x))


def transform(angle, scale, dx, dy):
    mat = cv2.getRotationMatrix2D((256., 290.), angle, scale)
    mat[:, 2] += [dx, dy]
    return mat


def resample(pic, matrix):
    return cv2.warpAffine(pic, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT_101)


def decode_views(source, decode):
    if source.shape != (512, 512, 3) or source.dtype != np.uint8:
        raise ValueError("Expected 512px aligned BGR image")
    clean = screen_route(source)[0]
    light = shadows(clean)
    views = [decode(clean)]
    for angle, scale, dx, dy, flip, pic in (
            (-5., .91, -11, 6, False, clean),
            (5., 1.09, 11, -6, True, light),
            (0., 1., 0, 10, False, blur(light, 1.6))):
        matrix = transform(angle, scale, dx, dy)
        sample = resample(pic, matrix)
        result = cv2.flip(decode(cv2.flip(sample, 1)), 1) if flip else decode(sample)
        views.append(resample(result, cv2.invertAffineTransform(matrix)))
    return clean, np.stack(views)


def pack(eligible, scores, different):
    """Maximize distinct coverage first and average fit within equal sizes."""
    for size in range(len(eligible), 0, -1):
        groups = [g for g in combinations(eligible, size)
                  if all(different(i, j) for i, j in combinations(g, 2))]
        if groups:
            winner = max(groups, key=lambda g: sum(scores[i] for i in g))
            return sorted(winner, key=lambda i: -scores[i])
    return []


def contrast(picture):
    y = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype('f')
    band = blur(y, .9)-blur(y, 3.)
    centers = ((193, 240), (319, 240), (256, 308), (256, 370))
    return [float(band[v-24:v+24, u-40:u+40].std()) for u, v in centers]


def face_only(clean, decoded):
    """Preserve measured margins after moving and resampling the crop."""
    y, x = np.indices(clean.shape[:2], dtype='f')
    radius = np.hypot((x-256.)/205., (y-278.)/223.)
    alpha = np.clip((1.-radius)/.21, 0., 1.)
    alpha = (alpha*alpha*(3.-2.*alpha))[..., None]
    return pixels(clean*(1.-alpha)+decoded*alpha)


def assemble(clean, views, ratios, detect):
    if views.shape != (4, 512, 512, 3) or views.dtype != np.uint8:
        raise ValueError("Expected four decoded faces")
    x = clean.astype('f')
    # Keep the unadjusted lighting during the decoder call. Restore the
    # observed low frequencies before comparing all four proposals.
    corrected = []
    for q in views:
        y = attenuation(q, ratios).astype('f')
        corrected.append(face_only(clean, y+blur(x-y, 12.)))
    bank = np.stack([clean, *corrected])
    features = measured_features(bank, np.ones((512, 512), 'f'))
    fit = features@features[0]
    edge = np.array([float(edge_strength(q)) for q in bank])
    widths = (1., 2., 3., 4., 5., 7.)
    costs = np.array([[np.abs((blur(q.astype('f'), width)-x)[ROI]).mean()
                       for q in bank] for width in widths])
    k = int(np.argmin(np.median(costs[:, 1:], axis=1)))
    mae = costs[k]
    detected = [j for j in range(1, 5) if fit[j] >= .55 and detect(bank[j])]
    allowed = [j for j in detected if edge[j] >= .90*edge[0]]
    strength = np.array([contrast(p) for p in bank])
    if allowed:
        typical = np.median(strength[allowed], axis=0)
        allowed = [j for j in allowed if np.sum(strength[j] >= .80*typical) >= 3
                   and np.min(strength[j, :2]/np.maximum(.1, typical[:2])) >= .75]
    best = min((mae[j] for j in allowed), default=0.)
    eligible = [j for j in allowed if mae[j] <= 1.25*best+.5]
    quality = fit/(1.+mae)
    ids = pack(eligible, quality, distinct_views(bank, clean))
    return bank, dict(ids=ids, eligible=eligible, detected=detected,
                      contrast=strength.tolist(),
                      fit=fit.tolist(), edge=edge.tolist(),
                      mae=mae.tolist(), sigma=widths[k])


def candidates(source, decode, detect, ratios=(2.06339836, 1.28016067)):
    clean, views = decode_views(source, decode)
    bank, metrics = assemble(clean, views, ratios, detect)
    return bank[metrics['ids']], metrics