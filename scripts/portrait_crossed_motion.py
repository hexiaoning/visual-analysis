"""Explore motion on different generated textures of the same observation."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_paired_motion as paired


def _descriptor(pic):
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(y, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    band = small - cv2.GaussianBlur(small, (0, 0), 2.)
    parts = np.stack([band[y-7:y+7, x-11:x+11].flatten()
                      for x, y in ((48, 60), (80, 60), (64, 92))])
    return parts / np.maximum(3., np.std(parts, axis=1, keepdims=True))


def plan(existing, probes, count=3):
    """Cover two or more regions, using each texture and motion at most once."""
    if not existing or not probes or not 1 <= count <= 3:
        raise ValueError("Expected anchors, motion/texture probes and a small budget")
    selected = []
    distance = np.full(len(probes), np.inf)
    keys = list(probes)
    vectors = np.stack([probes[key] for key in keys])

    def update(anchor):
        local = np.mean((vectors - anchor)**2, axis=2)
        np.minimum(distance, np.median(local, axis=1), out=distance)

    for vector in existing:
        update(vector)
    for _ in range(count):
        i = int(distance.argmax())
        if distance[i] <= 0.:
            break
        a, b = keys[i]
        selected.append((a, b))
        update(vectors[i])
        for j, (u, v) in enumerate(keys):
            if a == u or b == v:
                distance[j] = -1.
    return selected


def render(raw, center, cost, variants, bank):
    """Four paired motions followed by four regenerated textures, already projected."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if len(variants) != 8 or not np.isfinite(cost) or cost < 0:
        raise ValueError("Expected eight variants and a finite nonnegative center cost")
    pool = [(center, cost), *variants]
    for pic, error in pool:
        if (pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or not camera.contains(raw, pic)
                or not np.isfinite(error) or error < 0):
            raise ValueError("Expected replay-checked parents and valid errors")
    anchors = [_descriptor(pic) for pic, e in pool if e**2 <= 2*cost**2]
    probes, results = {}, {}
    for a, field in enumerate(paired.fields(raw, center, bank), 1):
        if pool[a][1]**2 > 2*cost**2:
            continue
        for b in range(5, 9):
            parent, loss = pool[b]
            if loss**2 > 2*cost**2 or np.array_equal(parent, center):
                continue
            warped = paired.family.warp(parent, field)
            error = float(np.mean((np.float32(camera.forward(warped))-raw)**2)**.5)
            if error**2 <= 2*cost**2:
                probes[a, b] = _descriptor(warped)
                results[a, b] = warped, error
    if probes:
        for key in plan(anchors, probes):
            warped, error = results[key]
            yield camera.project_smooth(raw, warped), error, key
