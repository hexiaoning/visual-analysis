"""Reconstruct mid-frequency facial structure in the observed luminance frame."""
import cv2
import numpy as np

from portrait_joint_shutter_1021 import predict, fuse, smooth, screen_route
from portrait_echo_1008 import fit
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views
from portrait_aligned_novelty_1020 import prune


def reconstruct(raw, prior, nets):
    for im in (raw, prior):
        if im.shape != (512, 512, 3) or im.dtype != np.uint8:
            raise ValueError('Expected a 512px BGR8 image')
    pair = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (raw, prior)])
    small = np.stack([cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA) for x in pair])
    fine = predict(pair, nets[0])
    bank = fuse(fine, predict(small, nets[1]))
    y, x = np.indices(pair.shape[1:], dtype='f')
    mask = np.clip(np.minimum.reduce([x-60., 452.-x, y-64., 488.-y])/56., 0., 1.)
    # Preserve source chroma and geometry. Transfer only broad illumination.
    source, guide = pair
    base = raw.astype('f') + smooth(guide-source, 24.)[..., None]
    out = []
    for frame in bank:
        delta = frame-source
        corrected = base+(delta-smooth(delta, 16.))[..., None]
        out.append(np.clip(np.rint(prior+(corrected-prior)*mask[..., None]), 0, 255).astype('uint8'))
    return out


def choose(clean, pics, eligible, fallback):
    """Try a jointly distinct exposure pair before letting the midpoint veto both."""
    different = distinct_views(pics, clean)
    if eligible[1] and eligible[3] and different(1, 3):
        if len(prune(pics, [1, 3])) == 2:
            return [1, 3]
    return fallback


def propose(raw, prior, nets, detect):
    clean, _, screen = screen_route(raw)
    if screen:
        return [prior], dict(ids=[0], screen=True)
    pics = [prior, *reconstruct(clean, prior, nets)]
    replay = [fit(clean, p) for p in pics]
    edge = [float(edge_strength(p)) for p in pics]
    detection = [float(detect(p)) for p in pics]
    eligible = [d >= .32 and e >= .9*edge[0] and min(r['eye'], r['train']) >= .55
                for d, e, r in zip(detection, edge, replay)]
    different = distinct_views(pics, clean)
    first = 2 if eligible[2] else 0
    kept = [first]
    for j in (0, 1, 3):
        if j != first and eligible[j] and all(different(i, j) for i in kept):
            kept.append(j)
    return pics, dict(ids=choose(clean, pics, eligible, prune(pics, kept)), eligible=eligible, edge=edge,
                      eye=[r['eye'] for r in replay], detection=detection)


def infer_crop(raw, models, predict_prior, landmark_net, detect, detector_net, nets):
    """Generate from one observation. The ids in the returned record control display."""
    from portrait_single_frame_1015 import infer_crop as infer_prior
    images, selection = infer_prior(raw, models, predict_prior, landmark_net, detect, detector_net)
    ids = selection['ids']
    if len(set(ids)) != len(ids) or any(j < 0 or j >= len(images) for j in ids):
        raise ValueError("Invalid prior indices")
    if len(ids) != 1:
        return [images[j] for j in ids], dict(ids=list(range(len(ids))), previous_pair=len(ids) > 1)
    return propose(raw, images[ids[0]], nets, detect)