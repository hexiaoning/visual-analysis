"""Combine competing reconstructions of one face, without reference frames."""
import cv2
import numpy as np


def _smooth(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def _bands(pic):
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    scales = [y] + [_smooth(y, s) for s in (1., 2.5, 6., 14.)]
    return [u-v for u, v in zip(scales, scales[1:])]


def _agreement(a, b):
    aa, ab, bb = (_smooth(x, 5.) for x in (a*a, a*b, b*b))
    cosine = ab / np.sqrt((aa+.04)*(bb+.04))
    balanced = b * np.clip(np.sqrt((aa+.04)/(bb+.04)), .5, 1.35)
    return np.clip(cosine, 0., 1.), balanced


def consolidate(anchor, alternatives):
    """Fuse supported edges and test two coherent departures from consensus.

    Each alternative contributes a normalized residual, so a large contrast
    alone cannot dominate. Disagreements are kept spatially coherent by
    choosing a single pair of alternative indices for all bands and regions.
    """
    if not 1 <= len(alternatives) <= 4:
        raise ValueError("expected one to four alternatives")
    for pic in [anchor, *alternatives]:
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("expected 512px BGR8 crops")
    base = anchor.astype('f')
    total = np.zeros(base.shape[:2], 'f')
    hypotheses = np.zeros((len(alternatives), *total.shape), 'f')
    profiles = [_bands(pic) for pic in alternatives]
    for level, a in enumerate(_bands(anchor)):
        pairs = [_agreement(a, profile[level]) for profile in profiles]
        weights, bands = (np.stack(v) for v in zip(*pairs))
        shared = ((bands-a) * weights).sum(0)/(1. + weights.sum(0))
        total += shared
        # Allow larger displacements in coarse shape than in fine texture.
        variations = bands - bands.mean(0)
        scale = (.35, .65, 1., 1.25)[level]
        hypotheses += scale * variations * (1. - .5*weights)
    consensus = base + total[..., None]
    region = hypotheses[:, 172:418, 120:392]
    distances = np.array([[np.mean((x-y)**2) for y in region] for x in region])
    i, j = np.unravel_index(distances.argmax(), distances.shape)
    outputs = [consensus]
    if distances[i, j] > 0:
        outputs.extend(consensus + hypotheses[k, ..., None] for k in (i, j))
    result = np.clip(np.rint(outputs), 0, 255).astype(np.uint8)
    if len(result) == 3 and np.array_equal(result[1], result[2]):
        return result[:1]
    return result

def restore_contrast(anchor, estimate):
    """Restore lost band energy while retaining the consensus geometry."""
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (anchor, estimate)):
        raise ValueError("expected 512px BGR8 crops")
    restored = estimate.astype('f')
    for a, b in zip(_bands(anchor)[:2], _bands(estimate)[:2]):
        energy = np.sqrt((_smooth(a*a, 6.) + .1)/(_smooth(b*b, 6.) + .1))
        restored += ((np.clip(energy, 1., 1.6)-1.)*b)[..., None]
    return np.clip(np.rint(restored), 0, 255).astype(np.uint8)


def select_candidates(record, *, maximize_coverage=False):
    """Prefer resolved consensus, then its contrast repair or the original.

    Every added estimate must separately pass the acuity and replay gates
    and be distinct from all retained estimates. Do not duplicate a consensus
    solely because its band contrast changed.
    """
    from portrait_exposure_replay_1038 import choose

    if len(record["rows"]) != 5:
        raise ValueError("expected prior, consensus, two modes and contrast repair")
    quality = []
    for row in record["rows"]:
        eye, train, det = row["eye"], row["train"], row["detector"]
        if not np.isfinite([eye, train, det]).all():
            raise ValueError("invalid screen scores")
        ok = row["clear"] and min(eye, train) >= .55 and det >= .32
        quality.append(eye + train if ok else None)
    if quality[1] is not None:
        quality[4] = None
    preferred = next((i for i in (1, 4, 0) if quality[i] is not None), None)
    links = record["links"]
    if maximize_coverage:
        diverse = choose(quality, links)
        if len(diverse) > 1:
            return diverse
    if preferred is not None:
        adjacent = {x for pair in links if preferred in pair for x in pair}
        quality = [score if j == preferred or j in adjacent else None
                   for j, score in enumerate(quality)]
    return choose(quality, links)


def adaptive(raw, pool, calibration, detect):
    """Back off local fusion only when the acuity check fails."""
    from portrait_reference_gate_1031 import features, resolved
    from portrait_exposure_replay_1038 import screen
    if len(pool) != 5:
        raise ValueError("expected five reconstructions")
    base, shared, left, right, repaired = pool
    kept = []
    weights = []
    for target in (shared, left, right):
        for weight in (1., .75, .5, .25):
            x = cv2.addWeighted(base, 1.-weight, target, weight, 0.)
            if resolved(features(x), calibration):
                kept.append(x)
                weights.append(weight)
                break
        else:
            kept.append(target)
            weights.append(1.)
    pics = np.stack([base, *kept, repaired])
    record = screen(raw, pics, calibration, detect)
    record['weights'] = weights
    record['joint'] = select_candidates(record)
    return pics, record