"""Choose complete distinct faces by agreement across decoder phases."""
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_joint_heads as joint
import portrait_repeatable_motion as motion
import portrait_shared_appearance as shared


VIEWS = (0, 1, 10, 11, 12, 13)


def _vectors(pictures):
    # Use a little positional tolerance, but keep eye and lip contrast.
    gray = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in pictures]).astype('f')
    features = []
    for lo, hi in ((1.5, 5.), (4., 13.)):
        band = np.stack([cv2.GaussianBlur(p, (0, 0), lo)-cv2.GaussianBlur(p, (0, 0), hi)
                         for p in gray])
        for x, y, w, h in ((192, 236, 58, 42), (320, 236, 58, 42),
                           (256, 288, 48, 42), (256, 366, 72, 44)):
            tile = band[:, y-h:y+h:3, x-w:x+w:3].reshape(len(pictures), -1)
            features.append(tile/np.sqrt(16.+np.mean(tile**2, axis=1, keepdims=True))/np.sqrt(tile.shape[1]))
    return np.concatenate(features, axis=1)/np.sqrt(len(features))


def evidence(pictures, witnesses):
    """One distance per whole face, plus localized penalties for unsupported edges."""
    n = len(pictures)
    if not witnesses or not set(witnesses) <= set(range(n)):
        raise ValueError("Missing phase witnesses")
    z = _vectors(pictures)
    gram = z@z.T
    diff = np.sqrt(np.maximum(0., gram.diagonal()[None, :]+gram.diagonal()[:, None]-2.*gram))
    np.fill_diagonal(diff, 0.)
    eye = np.stack([cv2.cvtColor(p[174:282, 112:400], cv2.COLOR_BGR2GRAY)
                    for p in pictures]).astype(np.float32)
    gradients = []
    for q in eye:
        a = cv2.GaussianBlur(q, (0, 0), 1.5)
        gx, gy = cv2.spatialGradient(np.uint8(a))
        gradients.append(cv2.GaussianBlur(cv2.magnitude(np.float32(gx), np.float32(gy)), (0, 0), 3.))
    gradients = np.stack(gradients)
    center = np.median(gradients[list(witnesses)], axis=0)
    spread = np.median(np.abs(gradients[list(witnesses)]-center), axis=0)
    unexpected = np.maximum(gradients-center-2.*spread-12., 0.)/(center+24.)
    local = unexpected.reshape(n, 6, 18, 16, 18).mean((2, 4))
    return diff, np.sort(local.reshape(n, -1), axis=1)[:, -4:].mean(1)


def choose(distances, risks, weights, eligible, distinct, limit, *, exact=False):
    """Exhaust all feasible sets under a small budget. Each witness picks one complete face."""
    n = len(weights)
    ids = tuple(sorted(eligible))
    if (not 1 <= n <= 15 or not 1 <= limit <= n or not ids or len(set(ids)) != len(ids)
            or not set(ids) <= set(range(n)) or distances.shape != (n, n) or risks.shape != (n,)
            or weights.shape != (n,) or not np.isfinite(weights).all() or np.any(weights < 0.)
            or not np.any(weights > 0.) or not np.isfinite(distances).all() or np.any(distances < 0.)
            or not np.isfinite(risks).all() or np.any(risks < 0.)):
        raise ValueError("Invalid cover data")
    active = weights > 0.
    prob = weights[active]/weights.sum()
    costs = distances[active]+risks[None, :]
    edges = {(a, b) for a, b in combinations(ids, 2) if distinct(a, b)}
    best = None

    def visit(group, options):
        nonlocal best
        if group and (not exact or len(group) == limit):
            loss = costs[:, group].min(1)
            score = float(prob@loss+.22*loss.max()+.18*max(risks[i] for i in group))
            key = (score, len(group), group)
            if best is None or key < best:
                best = key
        if len(group) == limit or (exact and len(group)+len(options) < limit):
            return
        for k, i in enumerate(options):
            visit((*group, i), [j for j in options[k+1:] if (i, j) in edges])

    visit((), ids)
    if best is None:
        raise ValueError("No feasible distinct set of the requested size")
    return list(best[-1])


def assess(raw, pictures, errors, *, screen=None, infer=None, count=None):
    """Screen preprojection errors first. On a photo, test final renderings again."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (len(pictures) != 15 or len(errors) != 15 or not np.isfinite(errors).all()
            or min(errors) < 0 or not all(camera.contains(raw, p) for p in pictures)):
        raise ValueError("Expected 15 valid candidates for the same observation")
    available = [i for i, err in enumerate(errors) if err**2 <= 2.*errors[0]**2]
    rows = {}
    if screen is not None:
        import portrait_appearance_screen as app
        if infer is None or not np.array_equal(app.style.screen_input(screen), raw):
            raise ValueError("Expected landmarks and matching screen observation")
        base, _ = shared._guidance(screen)
        rendered = list(pictures)
        for i in available:
            view = app.light.present(base, app.light.register(screen, pictures[i]))
            if i == 0:
                anchor = view
                first = shared.measure(screen, view)
            else:
                view = app.adapter.guard(view, anchor, keep_contours=True)
            rendered[i] = view
            s = shared.measure(screen, view) if i else first
            if (shared.supported(s) and s['mean'] >= first['mean']-.06
                    and s['correlation'] >= first['correlation']-.08):
                rows[i] = (i, view, s)
        available = list(rows)
        if not available:
            return []
        # Include only supported rendered pictures in the objective.
        pictures = rendered
        test = app.atlas.difference_test(pictures, infer, {})

        def distinct(a, b):
            return len(app._visible_subset([rows[a], rows[b]])) == 2 and test(a, b)
    else:
        rows = {i: (i, pictures[i], errors[i]) for i in available}
        distinct = patterns.supplement(pictures, motion.signatures(pictures))
    witnesses = [i for i in VIEWS if i in available] or available
    distances, penalty = evidence(pictures, witnesses)
    weights = np.zeros(len(pictures))
    weights[available] = .4
    weights[witnesses] = 1.
    # The fusion is an estimate made from the witnesses, not independent support.
    if 14 in available and len(available) > 1:
        weights[14] = 0.
    risk = .28*penalty+.07*np.maximum(0., np.array(errors)/max(errors[0], 1.e-6)-1.)
    if screen is not None:
        for i, _, s in rows.values():
            risk[i] += .35*(2.-s['correlation']-s['mean'])
    ids = choose(distances, risk, weights, available, lru_cache(None)(distinct),
                 count if count is not None else (4 if screen is not None else 7), exact=count is not None)
    return [rows[i] for i in ids]
