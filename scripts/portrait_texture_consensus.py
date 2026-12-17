"""Offline texture hypotheses from groups of registered, observation-matched patches."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_motion_families as motion
import portrait_registered_detail as detail


def groups(vectors, losses, count=4):
    """Cover different *supported* local patterns, including the best match."""
    if (vectors.ndim != 2 or losses.shape != (len(vectors),) or count < 1
            or not np.isfinite(vectors).all() or not np.isfinite(losses).all()
            or np.any(losses < 0.)):
        raise ValueError("Invalid local features or costs")
    if len(vectors) < 3:
        return []
    features = vectors / np.maximum(1.e-6, np.linalg.norm(vectors, axis=1, keepdims=True))
    distance = np.maximum(0., 1. - features@features.T)
    np.fill_diagonal(distance, 0.)
    relative = losses-losses.min()
    weights = np.exp(-np.minimum(40., relative/.12))
    weights /= weights.sum()
    neighbors = np.argsort(distance+.55*relative, axis=1, kind='stable')
    support = np.take_along_axis(distance, neighbors[:, :3], 1).mean(1)
    nearest = np.full(len(features), 2.)
    selected = []
    for _ in range(min(count, len(features))):
        score = np.minimum(distance, nearest)@weights + .32*relative + .14*support
        score[nearest < .04] = np.inf
        if not np.isfinite(score).any():
            break
        j = int(np.argmin(score))
        companions = [int(k) for k in neighbors[j] if k != j][:2]
        selected.append((j, *companions))
        nearest = np.minimum(nearest, distance[j])
    return selected


def consensus(anchor, others, *, gpu=False):
    """Align two neighbouring estimates, suppress isolated extremes and restore band energy."""
    if (len(others) != 2 or anchor.ndim != 2 or min(anchor.shape) < 16
            or any(p.shape != anchor.shape or p.dtype != np.float32
                   or not np.isfinite(p).all() for p in (anchor, *others))):
        raise ValueError("Expected three equally sized finite float32 detail planes")
    y, x = np.indices(anchor.shape, dtype=np.float32)
    samples = [anchor]
    for other in others:
        field = motion.correspond(other, anchor, gpu=gpu)
        samples.append(cv2.remap(other, x+field[..., 0], y+field[..., 1],
                                 cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
    stack = np.stack(samples)
    median = np.median(stack, axis=0)
    robust = median + np.clip(stack-median, -18., 18.).mean(axis=0)
    combined = .38*anchor + .62*robust

    def power(v):
        return cv2.GaussianBlur(v*v, (0, 0), 5.)
    typical = np.median(np.stack([power(p) for p in samples]), axis=0)
    gain = np.sqrt((typical+36.)/(power(combined)+36.))
    return combined*np.clip(gain, .86, 1.55)


def _modes(observation, box, bank, gpu):
    rows = bank.modes(observation, box, 14)
    if len(rows) < 3:
        return []
    vectors = np.stack([r[4] for r in rows])
    costs = np.array([r[0] for r in rows])
    return [(float(costs[j]), consensus(rows[j][3], [rows[k][3], rows[l][3]], gpu=gpu))
            for j, k, l in groups(vectors, costs)]


def render(raw, center, bank, *, gpu=False):
    """Replace local detail only. Keep the base chroma and all coarse measurements."""
    pitch = 512//joint._side(raw)
    camera = joint.BlockMeanCamera(pitch)
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("Center must reproduce the observation")
    if gpu and not cv2.ocl.useOpenCL():
        raise RuntimeError("OpenCL unavailable")
    gray = detail._gray(center)
    high = gray-cv2.GaussianBlur(gray, (0, 0), pitch*.50)
    observation = detail._gray(raw)
    regions = [(box, detail._window(box), _modes(observation, box, bank, gpu))
               for box in detail.REGIONS]
    # Cross the eye and mouth ranks. Do not force every region to change.
    for recipe in ((0, 0, 0), (1, None, 2), (2, 1, 1), (3, None, 3)):
        delta = np.zeros_like(high)
        for index, ((t, b, l, r), mask, modes) in zip(recipe, regions):
            if index is None or index >= len(modes):
                continue
            loss, texture = modes[index]
            weight = np.clip(.98-.68*loss, .50, .95)
            local = high[t:b, l:r]
            delta[t:b, l:r] += weight*mask*(texture-local)
        draft = np.uint8(np.clip(np.rint(center+delta[..., None]), 0., 255.))
        error = float(np.mean((np.float32(camera.forward(draft))-raw)**2)**.5)
        yield camera.project_smooth(raw, draft), error
