"""Generate and deduplicate a one-observation set of facial hypotheses."""
from itertools import permutations

import cv2
import numpy as np

from portrait_joint_shutter_1021 import predict, smooth
from portrait_echo_1008 import fit
from portrait_guided_phase import edge_strength
from portrait_aligned_novelty_1020 import prune
from portrait_retain_anchor import distinct_views


def align_slots(fine, wide):
    """Resolve the arbitrary slot order once across the entire face."""
    if fine.shape != (4, 512, 512) or wide.shape != fine.shape:
        raise ValueError('Expected four full-resolution maps')
    def features(z):
        crop = z[:, 180:420:2, 120:392:2]
        d = (crop-crop.mean(0)).reshape(4, -1)
        return d/np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.e-6)
    sim = features(fine)@features(wide).T
    order = max(permutations(range(4)), key=lambda p: sum(sim[i, j] for i, j in enumerate(p)))
    return wide[list(order)]


def render(raw, prior, nets):
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (raw, prior)):
        raise ValueError('Expected two aligned BGR8 images')
    pair = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (raw, prior)])
    small = np.stack([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA) for x in pair])
    fine = predict(pair, nets[0])
    coarse = predict(small, nets[1])
    wide = align_slots(fine, np.stack([cv2.resize(x, (512, 512), interpolation=cv2.INTER_CUBIC)
                                      for x in coarse]))
    y, x = np.indices((512, 512), dtype='f')
    mask = np.clip(np.minimum.reduce((x-64., 448.-x, y-80., 480.-y))/72., 0., 1.)
    bank = []
    for a, b in zip(fine, wide):
        delta = a+smooth(b-a, 2.)-pair[1]
        correction = np.clip(delta-smooth(delta, 16.), -60., 60.)
        bank.append(np.clip(np.rint(prior.astype('f')+(.85*mask*correction)[..., None]),
                            0, 255).astype('uint8'))
    return bank


def choose(raw, pics, detect):
    if len(pics) != 5:
        raise ValueError('Expected a prior and four hypotheses')
    scores = [float(detect(p)) for p in pics]
    edges = [float(edge_strength(p)) for p in pics]
    replay = [fit(raw, p) for p in pics]
    eligible = [j for j in range(5) if scores[j] >= .32 and edges[j] >= .9*edges[0]
                and min(replay[j]['eye'], replay[j]['train']) >= .55]
    different = distinct_views(pics, raw)
    kept = []
    for j in sorted(eligible, key=lambda i: replay[i]['eye']+replay[i]['train'], reverse=True):
        if all(different(i, j) for i in kept) and len(prune(pics, kept+[j])) > len(kept):
            kept.append(j)
    return dict(ids=kept, eligible=eligible, edge=edges, detect=scores,
                eye=[r['eye'] for r in replay], train=[r['train'] for r in replay])


def infer(raw, prior_fn, nets, detect):
    prior = prior_fn(raw)
    images = [prior, *render(raw, prior, nets)]
    return images, choose(raw, images, detect)


def sharp_first(raw, pics, record):
    """Rank newly predicted representatives by detail within a near-replay band."""
    ids = list(record['eligible'])
    if not ids:
        return dict(record, ids=[])
    scores = [min(x, y) for x, y in zip(record['eye'], record['train'])]
    if not all(np.isfinite(scores[j]) and np.isfinite(record['edge'][j]) for j in ids):
        raise ValueError('Invalid replay or edge strength')
    different = distinct_views(pics, raw)
    kept = []
    while ids:
        best = max(scores[j] for j in ids)
        near = [j for j in ids if scores[j] >= best-.02]
        first = max(near, key=lambda j: (record['edge'][j], scores[j]))
        ids.remove(first)
        if all(different(i, first) for i in kept) and len(prune(pics, kept+[first])) > len(kept):
            kept.append(first)
    return dict(record, ids=kept)


def infer_sharp(raw, prior_fn, nets, detect):
    pics, record = infer(raw, prior_fn, nets, detect)
    return pics, sharp_first(raw, pics, record)


def unsupported_texture(prior, candidate):
    """Measure new high-frequency contrast where the prior has smooth skin."""
    def bands(pic):
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')[155:419, 128:384]
        return y-smooth(y, 1.5), smooth(y, 1.5)-smooth(y, 5.)
    high, mid = bands(prior)
    diff = bands(candidate)[0]-high
    strength = cv2.blur(high**2+mid**2, (17, 17))
    quiet = strength <= np.percentile(strength, 35.)
    return float(np.sqrt(np.mean(diff[quiet]**2)/(1.+np.mean(high[quiet]**2))))


def refine_set(raw, previous, nets, detect):
    """Keep an existing gallery intact if the new bank reintroduces screen texture."""
    if not previous:
        return [], dict(ids=[], reason='no prior')
    pics = [previous[0], *render(raw, previous[0], nets)]
    noise = [unsupported_texture(previous[0], p) for p in pics[1:]]
    trusted = [p for p, q in zip(pics[1:], noise) if q <= 1.]
    if not trusted:
        return list(previous), dict(ids=list(range(len(previous))), reason='texture', noise=noise)
    if len(trusted) < 4:
        # Never rank a rejected output in place of a missing slot.
        return list(previous), dict(ids=list(range(len(previous))), reason='partial', noise=noise)
    record = choose(raw, pics, detect)
    if not record['ids']:
        return list(previous), dict(ids=list(range(len(previous))), reason='no proposal', noise=noise)
    return pics, dict(record, noise=noise)


def single_image(raw, previous_fn, nets, detect):
    """Previous callback returns only the accepted gallery for this input."""
    return refine_set(raw, previous_fn(raw), nets, detect)