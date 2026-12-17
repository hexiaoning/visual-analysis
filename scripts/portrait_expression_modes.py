"""Joint expression hypotheses from observation-matched eye and mouth bands."""
from itertools import product

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_registered_detail as detail
import portrait_texture_consensus as texture
import portrait_texture_polish as polish


def profile(band, eyes):
    """Measure signed line structure, not the identity or gaze of a subject."""
    width = 256 if eyes else 192
    if band.shape != (128, width) or not np.isfinite(band).all():
        raise ValueError("Invalid expression band")
    smooth = cv2.GaussianBlur(np.float32(band), (0, 0), 2.)
    # Compare the positions and spread of dark and light features. Keep
    # left and right as a single state so divergent changes are not free.
    fields = []
    for cx in ((64, 192) if eyes else (96,)):
        w = 36 if eyes else 56
        a = smooth[52:106, cx-w:cx+w]
        y, x = np.indices(a.shape, np.float32)
        x, y = (x-w)/w, (y-27.)/27.
        window = np.exp(-1.5*(x*x+y*y))
        terms = []
        for sign in (-1., 1.):
            weight = window*np.maximum(sign*a, 0.)**1.5
            scale = weight.sum()+1.e-5
            dx, dy = (x*weight).sum()/scale, (y*weight).sum()/scale
            spread = np.sqrt(((y-dy)**2*weight).sum()/scale)
            terms.extend([dx, dy, spread, ((x-dx)**2*weight).sum()/scale,
                          ((x*x-.25)*y*weight).sum()/scale])
        fields.append(terms)
    return np.float32(fields).ravel()


def _modes(observation, box, bank, base):
    matches = bank.modes(observation, box, 16)
    if len(matches) < 3:
        return [(0., base, 0.)], np.zeros((1, 1))
    features = np.stack([profile(a, box == detail.REGIONS[0])
                         for a in [base, *[m[3] for m in matches]]])
    features = (features-features[0])/np.maximum(features.std(0), .045)
    distances = np.sqrt(np.mean((features[:, None]-features[None])**2, axis=2))
    costs = np.array([m[0] for m in matches])
    # The exact projected estimate is always an option for either part.
    modes = [(0., base, 0.)]
    for i, m in enumerate(matches):
        priority = distances[i+1, 1:] + 2.*(costs-costs.min())
        priority[i] = np.inf
        companions = np.argsort(priority, kind='stable')[:2]
        supported = float(priority[companions].mean())
        modes.append((float(m[0]), (m[3], [matches[j][3] for j in companions]), supported))
    return modes, distances


def plan(parts, count=4):
    """Choose representatives of complete expressions covering the long tail."""
    if len(parts) != 2 or not isinstance(count, int) or not 1 <= count <= 8:
        raise ValueError("Expected eye and mouth alternatives and a small budget")
    states = np.asarray(list(product(*(range(len(p[0])) for p in parts))))
    penalty = np.zeros(len(states))
    gaps = np.zeros((len(states), len(states)))
    for ids, (modes, distances) in zip(states.T, parts):
        if not 1 <= len(modes) <= 17 or distances.shape != (len(modes), len(modes)):
            raise ValueError("Invalid expression state count")
        if not np.isfinite(distances).all() or np.any(distances < 0):
            raise ValueError("Invalid expression distance")
        cost = np.array([r[0] for r in modes])
        support = np.array([r[2] for r in modes])
        if len(cost) > 1:
            cost[0] = cost[1:].min()
        penalty += (cost-cost.min())[ids]+.08*support[ids]
        gaps = np.maximum(gaps, distances[ids[:, None], ids])
    nearest = gaps[0].copy()
    weights = np.exp(-4.*penalty)
    weights /= weights.sum()
    selected = []
    tail = max(1, len(states)//8)
    for _ in range(count):
        after = np.minimum(nearest, gaps)
        risk = after@weights+.65*np.partition(after, -tail, axis=1)[:, -tail:].mean(1)
        risk += .2*penalty
        risk[nearest < .55] = np.inf
        if not np.isfinite(risk).any():
            break
        i = int(risk.argmin())
        selected.append(tuple(map(int, states[i])))
        nearest = after[i]
    return selected


def drafts(raw, center, bank, *, gpu=False):
    pitch = 512//joint._side(raw)
    camera = joint.BlockMeanCamera(pitch)
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("Center must reproduce the input")
    gray = detail._gray(center)
    high = gray-cv2.GaussianBlur(gray, (0, 0), .50*pitch)
    observation = detail._gray(raw)
    boxes = (detail.REGIONS[0], detail.REGIONS[2])
    parts = []
    for box in boxes:
        t, b, l, r = box
        parts.append(_modes(observation, box, bank, high[t:b, l:r]))
    cache = {}
    for recipe in plan(parts):
        delta = np.zeros_like(high)
        for k, index in enumerate(recipe):
            if not index:
                continue
            t, b, l, r = boxes[k]
            loss, (anchor, others), _ = parts[k][0][index]
            if (k, index) not in cache:
                cache[k, index] = texture.consensus(anchor, others, gpu=gpu)
            residual = cache[k, index]-high[t:b, l:r]
            delta[t:b, l:r] = detail._window(boxes[k])*residual*np.clip(1.-.55*loss, .55, .95)
        pic = np.uint8(np.clip(np.rint(center+delta[..., None]), 0., 255.))
        cost = float(np.mean((np.float32(camera.forward(pic))-raw)**2)**.5)
        yield camera.project_smooth(raw, pic), cost


def render(raw, center, bank, encode, restore):
    """Re-render each draft with fixed coarse style and retain both replay costs."""
    rows = list(drafts(raw, center, bank))
    if not rows:
        return
    refined = polish.refine(raw, center, (pic for pic, _ in rows), encode, restore)
    for (draft, initial), (pic, final) in zip(rows, refined, strict=True):
        yield draft, initial, pic, float(np.hypot(initial, final))
