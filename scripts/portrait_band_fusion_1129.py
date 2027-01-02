"""Blend directional bands according to strip resolution and local agreement."""
import cv2
import numpy as np

from portrait_strip_camera_1119 import observe, project


def fuse(obs, prediction, prior):
    if (obs.shape != (128, 32, 3) or obs.dtype != np.uint8
            or prior.shape != (512, 512, 3) or prior.dtype != np.uint8
            or prediction.shape != (512, 512) or not np.isfinite(prediction).all()):
        raise ValueError('expected a finite luminance estimate and an aligned BGR prior')
    a = prediction.astype('f')
    b = cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY).astype('f')
    def blur(q, sx, sy):
        return cv2.GaussianBlur(q, (0, 0), sx, sigmaY=sy)
    def avg(q):
        return cv2.boxFilter(q, -1, (25, 25))
    # Horizontal detail is undersampled by a factor of four relative to vertical.
    # Keep vertical shading from the measurements. Rely more on the prior
    # for short horizontal transitions when the broader contours align.
    low = blur(a, 6., 2.)
    u, v = a-blur(a, 7., 5.), b-blur(b, 7., 5.)
    agreement = avg(u*v)/np.sqrt((avg(u*u)+4.)*(avg(v*v)+4.))
    w = .38+.54*np.clip(agreement, 0., 1.)
    predicted = blur(a, .65, .95)-low
    guided = b-blur(b, 6., 2.)
    common = low+w*guided+(1.-w)*predicted
    color = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC).astype('f')
    chroma = color-cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)[..., None]
    return project(obs, chroma+common[..., None])


def alternatives(obs, center):
    if not np.array_equal(observe(center), obs):
        raise ValueError('inconsistent observation')
    y, x = np.indices((512, 512), dtype='f')
    sign = np.tanh((x-256.)/32.)
    box = np.exp(-.5*(((y-292.)/118.)**6+((x-256.)/130.)**6))
    # Test coherent motion across upper and lower parts without local overshoot.
    field = box*sign*np.tanh((302.-y)/28.)
    out = [center]
    for span in (5., 9.):
        for side in (-1., 1.):
            q = cv2.remap(center, x+side*span*field, y, cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT101)
            out.append(project(obs, q))
    return np.stack(out)


def retry(obs, center, prior):
    """Recheck a rejected center after damping periodic texture and adding prior detail."""
    from portrait_center_retention_1122 import suppress_peaks
    if not np.array_equal(observe(center), obs) or not np.array_equal(observe(prior), obs):
        raise ValueError('retry requires projected inputs')
    center = suppress_peaks(obs, center)
    prior = suppress_peaks(obs, prior)
    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
    y = gray(prior)
    fine = y-cv2.GaussianBlur(y, (0, 0), 1.35)
    result = [center, prior]
    for amount in (.35, .7):
        q = project(obs, center+amount*fine[..., None])
        result.append(suppress_peaks(obs, q))
    return np.stack(result)

def select_bank(obs, views, calibration, detect, floor, minimum):
    """Freeze one output group before any comparison with paired references."""
    from portrait_directional_novelty_1120 import guarded, select
    from portrait_exposure_replay_1038 import choose
    if (views.shape != (6, 512, 512, 3) or
            not all(np.array_equal(observe(q), obs) for q in views)):
        raise ValueError('expected six consistent views')
    raw = cv2.resize(obs, (512, 512), interpolation=cv2.INTER_CUBIC)

    def evaluate(pics):
        report = select(raw, pics, calibration, detect, floor)
        valid = guarded(report, pics, minimum)
        scores = [s if q >= minimum else None for s, q in
                  zip(report['scores'], valid['coherence'])]
        return report, valid, scores

    report, valid, scores = evaluate(views)
    if scores[0] is None:
        extra = retry(obs, views[0], views[5])
        audit, _, values = evaluate(extra)
        for j in (0, 2, 3, 1):
            if values[j] is not None:
                return extra[[j]], [audit['rows'][j]], 'retry'
    anchor = next((j for j in (0, 5) if scores[j] is not None), None)
    ids = valid['ids']
    if anchor is not None:
        edges = report['directional']
        peers = {j if k == anchor else k for j, k in edges if anchor in (j, k)}
        ids = [anchor]+choose([s if j in peers else None for j, s in enumerate(scores)], edges)
    return views[ids], [report['rows'][j] for j in ids], 'primary'