"""Sample localized detail from a fixed training dictionary, conditioned on one code."""
import cv2
import numpy as np

from portrait_regions_946 import fields
from portrait_shared_observation_942 import project


def _means(batch, size):
    n = batch.shape[-1]//size
    return batch.reshape(-1, size, n, size, n).mean((2, 4), dtype=np.float32)


def _unit(values):
    centered = values-values.mean(1, keepdims=True)
    return centered/np.sqrt(np.sum(centered**2, axis=1, keepdims=True)+1.e-6)


def dictionary(images):
    if (images.ndim != 3 or images.dtype != np.uint8 or images.shape[1:] != (256, 256)
            or len(images) < 16):
        raise ValueError("Expected at least 16 grayscale training faces at 256px")
    return {s: _means(images, s) for s in (16, 32, 64)} | {256: images}


def _descriptors(batch, u, v, scale):
    n = scale//16
    a = batch[:, (v-2)*n:(v+2)*n, (u-2)*n:(u+2)*n]
    gx = np.diff(a, axis=2).reshape(len(a), -1)
    gy = np.diff(a, axis=1).reshape(len(a), -1)
    return np.concatenate([_unit(a.reshape(len(a), -1)), _unit(np.column_stack((gx, gy)))], 1)


def _choose(db, target, u, v, count):
    # Only the 16px term is measured. Larger scales provide weak shape priors.
    score = 0.
    for s, weight in [(16, .55), (32, .30), (64, .15)]:
        desc = _descriptors(db[s], u, v, s)
        query = _descriptors(target[s], u, v, s)[0]
        score = score+weight*(desc@query)
    shortlist = np.argsort(-score, kind="stable")[:64]
    local = desc[shortlist]
    selected = []
    rank = score[shortlist].copy()
    for _ in range(count):
        k = int(np.argmax(rank))
        selected.append(k)
        rank = np.minimum(rank, score[shortlist]-.16*(local@local[k]))
        rank[selected] = -np.inf
    return shortlist[selected]


def _band(x):
    return x-cv2.GaussianBlur(x, (0, 0), 12.)


def _power(x):
    return np.sqrt(cv2.boxFilter(x*x, -1, (51, 51))+4.)


def generate(code, guide, anchor, db, count=8):
    """Guide and anchor must be generated from the same observation."""
    if (code.shape != (16, 16) or code.dtype != np.uint8 or code.max() > 31 or
            guide.shape != (32, 32) or guide.dtype != np.uint8 or
            anchor.shape != (512, 512) or anchor.dtype != np.uint8 or
            type(count) is not int or not 1 <= count <= 16):
        raise ValueError("Expected five-bit code, 32px guide, 512px anchor and 1..16 modes")
    target = {16: code[None].astype('f')*8.+3.5, 32: guide[None].astype('f'),
              64: _means(anchor, 64)}
    _, masks = fields()
    choices = np.stack([_choose(db, target, u, v, count)
                        for u, v in [(6, 7), (10, 7), (8, 10), (8, 12)]], axis=1)
    center = project(code, 32, anchor)
    ref = center.astype('f')
    band = _band(ref)
    energy = _power(band)
    support = masks.sum(0)
    residuals = []
    for group in choices:
        replacement = np.zeros_like(ref)
        for mask, idx in zip(masks, group):
            donor = cv2.resize(db[256][idx].astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
            detail = _band(donor)
            replacement += mask*detail*np.clip(energy/_power(detail), .45, 1.8)
        residuals.append(replacement-support*band)

    def render(change):
        candidate = np.rint(ref+change).clip(0, 255).astype(np.uint8)
        return project(code, 32, candidate)

    result = [center, render(.5*np.mean(residuals, 0))]
    for change in residuals:
        result.append(render(.42*change))
        result.append(render(.83*change))
    return np.stack(result), choices


def synthesize(code, model, db, restore, count=8, *, contours=True):
    """Run the full single-observation path. restore accepts and returns grayscale bytes."""
    from portrait_lift_944 import propose
    from portrait_branches import measured_features
    from portrait_guided_phase import edge_strength
    from portrait_retain_anchor import distinct_views

    guide = propose(code, model)[0]
    query = cv2.resize(guide.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    anchor = restore(query.clip(0, 255).astype(np.uint8))
    pics, indices = generate(code, guide, anchor, db, count)
    if contours:
        pics = deform(pics, code)
    x = [cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in pics]
    sharp = np.array([edge_strength(p) for p in x])
    z = measured_features(x, np.ones((512, 512), 'f'))
    agreement = z@z[0]
    obs = cv2.resize(code*8+3, (512, 512), interpolation=cv2.INTER_CUBIC)
    diff = distinct_views(x, cv2.cvtColor(obs, cv2.COLOR_GRAY2BGR))
    ids = [0]
    for j in np.argsort(-agreement, kind='stable').tolist():
        if j == 0 or sharp[j] < .8*sharp[0] or agreement[j] < .45:
            continue
        if all(diff(j, k) for k in ids):
            ids.append(j)
    return pics, ids, sharp, agreement, indices


def deform(pictures, code):
    """Transport center texture toward donor contours without copying donor pixels."""
    if (pictures.ndim != 3 or pictures.shape[1:] != (512, 512)
            or pictures.dtype != np.uint8 or len(pictures) < 4 or len(pictures) % 2):
        raise ValueError("Expected center, average and weak/strong pairs")
    grid, masks = fields()
    support = masks.sum(0)[..., None]

    def structure(x):
        small = cv2.resize(x, (256, 256), interpolation=cv2.INTER_AREA).astype('f')
        band = small-cv2.GaussianBlur(small, (0, 0), 6.)
        return np.clip(128.+45.*band/_power(band), 0., 255.).astype(np.uint8)

    center = pictures[0]
    reference = structure(center)
    result = [center]
    for q in pictures[3::2]:
        flow = cv2.calcOpticalFlowFarneback(structure(q), reference, None,
                                           .5, 3, 19, 4, 7, 1.5, 0)
        flow = cv2.GaussianBlur(flow, (0, 0), 4.)
        delta = cv2.resize(flow, (512, 512), interpolation=cv2.INTER_LINEAR)
        motion = support*14.*np.tanh(delta/7.)
        view = cv2.remap(center, grid+motion, None, cv2.INTER_CUBIC)
        result.append(project(code, 32, view))
    return np.stack(result)
