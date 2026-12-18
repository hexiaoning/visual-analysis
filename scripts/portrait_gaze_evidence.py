"""Predict signed gaze and inner-mouth contrast from one observed portrait."""
import cv2
import numpy as np

import portrait_contour_evidence as contour

S = np.r_[contour.S, 3., 1.4, 40.]


def measure(pic, points):
    """Scaled landmark offsets and a contrast cue, not a teeth classifier."""
    if pic.dtype != np.uint8 or pic.shape != (512, 512, 3):
        raise ValueError('Expected aligned BGR8 portrait')
    eyes, u, v, scale = contour.pose.stats.frame(points)
    pupil = (points[96:]-eyes).mean(0)/scale
    g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(g)
    cv2.fillPoly(mask, [np.rint(points[76:88]).astype('i')], 1)
    cv2.fillPoly(mask, [np.rint(points[88:96]).astype('i')], 2)
    if not (mask == 1).any() or not (mask == 2).any():
        raise ValueError('Empty lip or mouth region')
    contrast = np.percentile(g[mask == 2], 75)-np.median(g[mask == 1])
    return np.r_[contour.pose.stats.measurements(points), pupil@u, pupil@v, contrast]/S


def _features(raw):
    eyes, nose, mouth = contour._patches(raw)
    # Include the nose because head yaw helps disambiguate gaze.
    return np.concatenate([eyes, .60*nose], 1), mouth


def _kernel(x, y, odd):
    a = x[:, 0]@y[:, 0].T
    b = x[:, 0]@y[:, 1].T
    d = (x[:, 0]**2).sum(1)[:, None]+(y[:, 0]**2).sum(1)

    def score(s):
        return .20*s+.5*np.exp(-.72*np.maximum(0., d-2*s))
    return score(a)+(-1 if odd else 1)*score(b)


def fit(images, labels):
    """Leave out each image and its reflection together when estimating errors."""
    if len(images) < 32 or np.shape(labels) != (len(images), 12) or not np.isfinite(labels).all():
        raise ValueError('Expected paired training crops and twelve observables')
    patches = [_features(q) for q in images]
    eyes, mouth = map(np.stack, zip(*patches))
    t = np.array(labels, float)[:, 6:9]/S[6:]
    coeff, errors = [], []
    for j, features in enumerate((eyes, eyes, mouth)):
        k = _kernel(features, features, j == 0)
        # Constant component for the two reflection-even targets.
        if j:
            k += 2.
        inv = np.linalg.solve(k+.38*np.eye(len(k)), np.eye(len(k)))
        beta = inv@t[:, j]
        coeff.append(beta)
        errors.append(beta/np.diag(inv))
    return dict(eyes=eyes, mouth=mouth, coeff=np.stack(coeff), errors=np.stack(errors, 1))


def estimate(raw, model):
    eyes, mouth = _features(raw)
    predictions = []
    for j, part in enumerate((eyes, eyes, mouth)):
        k = _kernel(part[None], model['eyes' if j < 2 else 'mouth'], j == 0)
        predictions.append(float((k+2.*(j != 0))[0]@model['coeff'][j]))
    result = np.array(predictions)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite regression result')
    return result


def scenarios(raw, states, middle, residual, model):
    """Joint mouth contrast and opening. Always sample both eyes together."""
    states = np.asarray(states, float)
    if states.shape != (13, 9) or not np.isfinite(states).all():
        raise ValueError('Expected thirteen complete measurements')
    decoded = np.median(states[:5, 6:], 0)
    guide = estimate(raw, model)
    center = decoded+np.array([.48, .22, .38])*np.clip(guide-decoded, -1.8, 1.8)
    support = contour.support(middle, residual)
    error = model['errors']
    choose = np.random.default_rng(714).permutation(len(error))
    draws = np.resize(choose, len(support))
    delta = np.clip(error[draws], -2., 2.)
    extra = center+.80*delta
    # For a closing mouth, bright interior is less likely. Preserve both
    # signs for an open mouth. Do not force a smile into a closed one.
    aperture = support[:, 4]*S[4]
    extra[:, 2] = np.minimum(extra[:, 2], -.22+.32*np.maximum(aperture, 0.))
    return np.column_stack((support, extra))
