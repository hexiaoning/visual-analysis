"""Cover single-image appearance modes at the existing display budget."""
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

import portrait_joint_heads as joint


def _features(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR8 image")
    return joint.bands(cv2.resize(pic, (128, 128), interpolation=cv2.INTER_AREA))


def _differences(features):
    """Relative contrast and location of contours, with a noise floor per region."""
    distances = []
    for level in zip(*features):
        for area in zip(*level):
            flat = np.stack(area).reshape(len(features), -1).astype(np.float64)
            flat -= flat.mean(axis=1, keepdims=True)
            flat /= np.sqrt(np.mean(flat**2, axis=1, keepdims=True)+9.)
            gram = flat@flat.T/flat.shape[1]
            norm = gram.diagonal()
            distances.append(np.sqrt(np.maximum(0., norm[:, None]+norm[None, :]-2.*gram)))
    d = np.stack(distances).reshape(2, 4, len(features), len(features))
    # Each demand represents a whole appearance. The same output must
    # explain its eyes, nose and mouth, even when different regions disagree.
    per_region = .4*d[0]+.6*d[1]
    return .55*per_region.mean(axis=0)+.45*per_region.max(axis=0)


def costs(raw, head, pictures, *, screen=False):
    """Compare plausible contours with all independent decoder heads and their reflections."""
    joint._side(raw)
    if not 1 <= len(pictures) <= 33:
        raise ValueError("Expected between one and 33 pictures")
    features = [_features(p) for p in pictures]
    for mirrored in (False, True):
        view = cv2.flip(raw, 1) if mirrored else raw
        for draft in joint.candidates(view, head):
            features.append(joint.bands(cv2.flip(draft, 1) if mirrored else draft))
    n = len(pictures)
    d = _differences(features)[:, :n]
    # Retain small but repeated differences across the ten conditional
    # previews. Compare regrets rather than absolute blur/contrast bias.
    hints = d[n:]-d[n:].min(axis=1, keepdims=True)
    pool = d[:n]
    scale = max(.08, float(np.quantile(pool, .75)))
    regularizer = hints.mean(axis=0)
    # A weaker prior on screen photographs, where the block camera is approximate.
    weight = .55 if screen else 1.
    return np.vstack([pool/scale, 2.*weight*hints/scale]), weight*regularizer/scale


def exchange(table, penalties, initial, different):
    """Improve a complete set with feasible one- and two-seat replacements."""
    loss = np.asarray(table, dtype=np.float64)
    penalty = np.asarray(penalties, dtype=np.float64)
    n = penalty.size
    initial = tuple(initial)
    if (not 1 <= n <= 33 or penalty.shape != (n,) or loss.shape != (n+10, n)
            or not np.isfinite(loss).all() or not np.isfinite(penalty).all()
            or loss.min() < 0. or penalty.min() < 0. or not initial
            or any(not isinstance(i, (int, np.integer)) or not 0 <= i < n for i in initial)
            or len(set(initial)) != len(initial)):
        raise ValueError("Invalid appearance costs or starting set")

    @lru_cache(None)
    def allowed(i, j):
        return bool(different(i, j))

    def distinct(i, j):
        return allowed(min(i, j), max(i, j))

    if not all(distinct(i, j) for i, j in combinations(initial, 2)):
        raise ValueError("Starting set contains a conflict")

    def objective(group):
        nearest = np.min(loss[:, group], axis=1)
        pool, previews = nearest[:n], nearest[n:]
        tail = max(1, n//5)
        return (pool.mean()+.45*np.partition(pool, -tail)[-tail:].mean()
                +.75*previews.mean()+.75*penalty[list(group)].mean())

    current = tuple(sorted(initial))
    score = objective(current)
    for _ in range(2*len(current)+1):
        alternatives = [i for i in range(n) if i not in current]
        conflicts = {i: set() for i in alternatives}
        for i in alternatives:
            for j in current:
                if not distinct(i, j):
                    conflicts[i].add(j)
                    if len(conflicts[i]) > 2:
                        break
        best = current
        for size in (1, 2):
            if size > len(current):
                break
            available = [i for i in alternatives if len(conflicts[i]) <= size]
            for add in combinations(available, size):
                required = set().union(*(conflicts[i] for i in add))
                if len(required) > size or (size == 2 and not distinct(*add)):
                    continue
                free = [j for j in current if j not in required]
                for drop in combinations(free, size-len(required)):
                    group = tuple(sorted([j for j in free if j not in drop]+list(add)))
                    value = objective(group)
                    if value < score-1e-9:
                        score, best = value, group
        if best == current:
            break
        current = best
    return initial if set(current) == set(initial) else current


def select(raw, head, faces, errors, initial, different):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (not 1 <= len(faces) <= 33 or len(errors) != len(faces)
            or any(not np.isfinite(e) or e < 0 for e in errors)
            or any(p.shape != (512, 512, 3) or p.dtype != np.uint8
                   or not camera.contains(raw, p) for p in faces)):
        raise ValueError("Expected replay-checked faces and valid projection costs")
    ids = [i for i, e in enumerate(errors) if e**2 <= 2.*errors[0]**2]
    if not set(initial).issubset(ids):
        raise ValueError("Invalid starting set")
    table, penalty = costs(raw, head, [faces[i] for i in ids])
    chosen = exchange(table, penalty, [ids.index(i) for i in initial],
                      lambda i, j: different(ids[i], ids[j]))
    return tuple(ids[i] for i in chosen)
