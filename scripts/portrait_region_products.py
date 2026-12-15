"""Choose joint eye, nose and mouth hypotheses from one photo's generated faces."""
from itertools import product

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_shape_atlas as atlas
import portrait_shape_statistics as stats


# Measure both eyes together, and count all mouth coordinates as one part.
PARTS = (slice(0, 2), slice(2, 3), slice(3, 6))
BOXES = ((164, 269, 116, 396), (264, 329, 192, 320), (331, 413, 158, 354))


def _feature(pic, box):
    t, b, l, r = box
    gray = np.float32(cv2.cvtColor(pic[t:b, l:r], cv2.COLOR_BGR2GRAY))
    response = cv2.GaussianBlur(gray, (0, 0), 1.8)-cv2.GaussianBlur(gray, (0, 0), 9.)
    z = cv2.resize(response, (32, 12), interpolation=cv2.INTER_AREA).ravel()
    return z/np.sqrt(np.sum(z*z)+len(z)*4.)


def _costs(pics, states):
    # Keep spatial texture alignment in the objective even for nearly equal
    # landmark measurements. A small shift must not erase a whole face mode.
    result = []
    for part, box in zip(PARTS, BOXES):
        vectors = np.stack([_feature(pic, box) for pic in pics])
        d = np.maximum(0., 1.-vectors@vectors.T)
        z = states[:, part]/atlas.SCALES[part]
        d += np.mean((z[:, None]-z[None, :])**2, axis=2)
        np.fill_diagonal(d, 0.)
        result.append(d/max(.75, float(np.percentile(d, 90))))
    return np.stack(result)


def _representatives(cost):
    """Bound the search over proposals, keeping all combinations in the loss."""
    chosen = [0]
    residual = cost[0].copy()
    for _ in range(min(len(cost)-1, 5)):
        index = int(residual.argmax())
        if residual[index] <= .05:
            break
        chosen.append(index)
        residual = np.minimum(residual, cost[index])
    return chosen


def plan(costs, fixed, count, *, seeds=()):
    """Minimize mean and tail miss over the Cartesian product of the three parts."""
    if (costs.ndim != 3 or costs.shape[0] != 3 or costs.shape[1] != costs.shape[2]
            or not 1 <= costs.shape[1] <= 18 or not np.isfinite(costs).all() or (costs < 0).any()
            or not 1 <= fixed <= costs.shape[1] or not isinstance(count, int) or not 1 <= count <= 12):
        raise ValueError("Expected three bounded distance matrices, anchors and a valid budget")
    size = costs.shape[1]
    targets = np.indices((size,)*3).reshape(3, -1)
    recipes = list(product(*map(_representatives, costs)))
    recipes.extend((j, j, j) for j in range(size))
    recipes.extend(seeds)
    recipes = list(dict.fromkeys(recipes))
    indices = np.asarray(recipes).T
    dist = sum(costs[k, indices[k, :, None], targets[k]] for k in range(3))/3.
    nearest = np.min([dist[recipes.index((j, j, j))] for j in range(fixed)], axis=0)
    offset = np.ravel_multi_index(indices, (size,)*3)
    # First choose a proposal covering the worst supported tail, then update
    # each target's loss using only complete faces selected so far.
    chosen = []
    tail = max(1, len(nearest)//12)
    for _ in range(count):
        eligible = nearest[offset] >= .135
        if not eligible.any():
            break
        after = np.minimum(dist[eligible], nearest)
        loss = after.mean(1)+np.partition(after, -tail, axis=1)[:, -tail:].mean(1)
        # Also reduce holes in each marginal. Otherwise most additions
        # can be spent on the part with the strongest outliers.
        for part, cost in enumerate(costs):
            seen = [*range(fixed), *(rc[part] for rc in chosen)]
            remaining = cost[seen].min(0)
            next_cost = np.minimum(cost[indices[part, eligible]], remaining)
            loss += .12*next_cost.mean(1)+.045*next_cost.max(1)
        j = np.flatnonzero(eligible)[int(loss.argmin())]
        if len(chosen) < len(seeds):
            anchor = recipes.index(seeds[len(chosen)])
            if eligible[anchor]:
                j = anchor
        nearest = np.minimum(nearest, dist[j])
        chosen.append(recipes[j])
    return chosen


def _changes(state):
    # Bound eyelid and lip expansion by what is already visible.
    eye = min(4.25, .42*max(0., state[0]))
    lip = min(12., .48*max(0., state[4]))
    up = np.array([eye, 8., 8., -10., lip, 4.5])
    raised = up.copy()
    raised[0] = min(eye, max(0., 20.-state[0]))
    raised[4] = min(lip, max(0., 43.-state[4]))
    return (raised, -up)


def _library(pictures, landmarks):
    pics, states, owners = [], [], []
    valid = []
    for j, (pic, points) in enumerate(zip(pictures, landmarks)):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected aligned BGR8 inputs")
        try:
            state = stats.measurements(points)
        except ValueError:
            continue
        valid.append((j, pic, points, state))
        pics.append(pic)
        states.append(state)
        owners.append((j, 0))
    fixed = len(valid)
    for j, pic, points, state in valid:
        basis = atlas._basis(points, state)
        for level, change in enumerate(_changes(state), 1):
            moved = atlas._warp(pic, basis, change)
            if moved is not None:
                pics.append(moved)
                # A proposal estimate, never used to grade the rendered face.
                states.append(state+change)
                owners.append((j, level))
    return pics, np.array(states), owners, fixed


def _masks():
    y, x = np.mgrid[128:448, 64:448]
    fields = []
    for t, b, l, r in BOXES:
        gap = np.minimum.reduce([y-t, b-y, x-l, r-x])
        u = np.clip((gap+13.)/26., 0., 1.)
        fields.append(np.float32(u*u*(3.-2.*u)))
    return fields/np.maximum(1., np.sum(fields, axis=0))


def render(pictures, landmarks, *, count=6, raw=None):
    """Recombine alternatives of this input only. Reproject if the camera is known."""
    if not 1 <= len(pictures) <= 6 or len(landmarks) != len(pictures):
        raise ValueError("Expected one to six faces and corresponding landmarks")
    camera = None
    if raw is not None:
        camera = joint.BlockMeanCamera(512//joint._side(raw))
        if not all(camera.contains(raw, p) for p in pictures):
            raise ValueError("Inconsistent observation")
    pics, states, owners, fixed = _library(pictures, landmarks)
    if not fixed:
        return
    masks = _masks()
    roi = np.s_[128:448, 64:448]
    base = np.float32(pictures[0][roi])
    # Retain both directions of mouth opening even if a neutral mouth
    # already covers most texture modes. Keep one stable source for these
    # two expression probes, and search the product for the other slots.
    seeds = []
    root = owners[0][0]
    if (root, 1) in owners and (root, 2) in owners:
        a, b = owners.index((root, 1)), owners.index((root, 2))
        seeds = [(a, b, a), (b, a, b)]
    for recipe in plan(_costs(pics, states), fixed, count, seeds=seeds):
        values = base.copy()
        for mask, key in zip(masks, recipe):
            values += mask[..., None]*(np.float32(pics[key][roi])-base)
        preview = pictures[0].copy()
        preview[roi] = np.uint8(np.rint(np.clip(values, 0., 255.)))
        error = None
        if camera is not None:
            error = float(np.mean((np.float32(camera.forward(preview))-raw)**2)**.5)
            preview = camera.project_smooth(raw, preview)
            if not camera.contains(raw, preview):
                raise ArithmeticError("Failed to reproduce observed pixels")
        yield tuple(owners[k] for k in recipe), preview, error
