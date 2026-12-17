"""Assemble single-observation alternatives from locally representative sharp renders."""
from itertools import product

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_joint_heads as joint
import portrait_repeatable_motion as motion


def distances(pictures):
    """Contrast-normalized band differences for paired eyes, nose and mouth."""
    bands = []
    for pic in pictures:
        gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
        small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        low = cv2.GaussianBlur(small, (0, 0), 2.)
        bands.append([small-low, low-cv2.GaussianBlur(small, (0, 0), 5.)])
    stack = np.stack(bands)
    result = []
    for top, bottom, left, right in ((104, 132, 72, 184), (138, 161, 106, 150),
                                     (168, 201, 88, 168)):
        tiles = stack[:, :, top:bottom, left:right].reshape(len(pictures), 2, -1)
        if top == 104:
            # Give each eye equal influence despite asymmetric lighting.
            tiles = tiles.reshape(len(pictures), 2, bottom-top, 2, -1)
            tiles = tiles.transpose(0, 1, 3, 2, 4).reshape(len(pictures), 4, -1)
        scale = np.sqrt(9. + (tiles**2).mean(axis=-1, keepdims=True))
        unit = tiles/scale
        gap = np.sqrt(np.mean((unit[:, None]-unit[None])**2, axis=(2, 3)))
        result.append(gap)
    return np.stack(result)


def recipes(gaps, count=5):
    """Cover the Cartesian product, starting from the three marginal medoids."""
    g = np.asarray(gaps, dtype=float)
    if (g.ndim != 3 or g.shape[0] != 3 or not 1 <= g.shape[1] <= 5 or
            g.shape[1] != g.shape[2] or not isinstance(count, int) or not 1 <= count <= 8):
        raise ValueError("Expected three distance matrices on one to five renders")
    if (not np.isfinite(g).all() or g.min() < 0 or not np.array_equal(g, g.transpose(0, 2, 1))
            or np.diagonal(g, axis1=1, axis2=2).any()):
        raise ValueError("Invalid regional distances")
    n = g.shape[1]
    states = np.array(list(product(range(n), repeat=3)))
    risks = np.stack([a[idx[:, None], idx] for a, idx in zip(g, states.T)])
    # A bad match on one feature cannot be canceled by two good ones.
    loss = .6*risks.max(axis=0)+.4*risks.mean(axis=0)
    center = g.mean(axis=2).argmin(axis=1)
    first = int(np.flatnonzero((states == center).all(axis=1))[0])
    chosen = [first]
    nearest = loss[first]
    tail = max(1, len(states)//8)
    for _ in range(count-1):
        if nearest.max() < .05:
            break
        after = np.minimum(nearest, loss)
        risk = after.mean(axis=1)+np.partition(after, -tail, axis=1)[:, -tail:].mean(axis=1)
        risk[nearest < .05] = np.inf
        i = int(risk.argmin())
        chosen.append(i)
        nearest = after[i]
    return [tuple(map(int, states[i])) for i in chosen]


def compose(pictures, recipe):
    """Crossfade along the nose bridge and philtrum, away from eyes and lips."""
    a, b, c = (pictures[i] for i in recipe)
    if len(set(recipe)) == 1:
        return a
    out = a.copy()
    out[278:324] = b[278:324]
    out[340:] = c[340:]
    for start, end, left, right in ((264, 278, a, b), (324, 340, b, c)):
        t = np.linspace(0., 1., end-start, dtype=np.float32)[:, None, None]
        mix = t*t*(3.-2.*t)
        out[start:end] = np.rint((1.-mix)*left[start:end]+mix*right[start:end])
    return out


def alternatives(raw, center, cost, refined):
    """Return supported mixtures with a conservative cost and parent indices."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    pool = [(center, cost), *refined]
    if len(pool) > 5:
        raise ValueError("Too many expression renders")
    for pic, error in pool:
        if (pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or not camera.contains(raw, pic)
                or not np.isfinite(error) or error < 0.):
            raise ValueError("Expected confirmed preimages and nonnegative errors")
    allowed = [i for i, (_, e) in enumerate(pool) if e**2 <= 2.*cost**2]
    pictures = [pool[i][0] for i in allowed]
    for recipe in recipes(distances(pictures)):
        parents = tuple(allowed[i] for i in recipe)
        mixed = compose(pictures, recipe)
        residual = np.float32(camera.forward(mixed))-raw
        error = float(np.hypot(max(pool[i][1] for i in parents), np.sqrt(np.mean(residual**2))))
        if error**2 <= 2.*cost**2:
            projected = camera.project_smooth(raw, mixed) if residual.any() else mixed
            yield projected, error, parents


def select(rows, *, keep_center):
    """The first mixture is the medoid. Only retain mutually distinct alternatives."""
    if not rows:
        raise ValueError("Missing baseline")
    pics, costs = zip(*rows)
    if len(rows) == 1:
        return [0]
    different = patterns.supplement(pics, motion.signatures(pics))
    anchor = 0 if keep_center else 1
    options = [i for i in range(len(rows)) if i != anchor]
    return [anchor, *motion.extend((anchor,), options, different, costs)]
