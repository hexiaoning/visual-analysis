"""Check both eye regions independently against the six decoder views on a screen crop."""
from itertools import combinations

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_phase_cover as cover
import portrait_shared_appearance as shared


def disagreement(image, pilots):
    """Third-best match per eye at both scales, after small translation search."""
    if len(pilots) != 6:
        raise ValueError("Expected six phase views")
    regions = patterns.patches(image)
    gaps = np.stack([patterns.gaps(regions, other)[:, :2] for other in pilots])
    if not np.isfinite(gaps).all():
        raise ValueError("Invalid local contrast")
    return np.sort(gaps, axis=0)[2]


def unsupported(gaps):
    fine, broad = gaps
    return (fine > .40) & (broad > .18)


def repair(image, donor, bad):
    """Replace only the conflicting periocular detail, preserving coarse lighting."""
    if image.dtype != np.uint8 or image.shape != (512, 512, 3) or donor.dtype != image.dtype or donor.shape != image.shape:
        raise ValueError("Expected two aligned color portraits")
    if np.shape(bad) != (2,):
        raise ValueError("Expected two eye flags")
    y, x = np.indices(image.shape[:2], dtype=np.float32)
    mask = np.zeros_like(y)
    for cx, replace in zip((192., 320.), bad):
        if replace:
            radius = np.hypot((x-cx)/62., (y-236.)/42.)
            mask = np.maximum(mask, np.clip((1.55-radius)/.78, 0., 1.))
    mask = mask*mask*(3.-2.*mask)
    delta = np.float32(donor)-image
    detail = delta-cv2.GaussianBlur(delta, (0, 0), 18.)
    return np.uint8(np.clip(np.rint(image+mask[..., None]*detail), 0., 255.))


def review(screen, rendered, rows, infer):
    """Preserve supported alternatives and retest repaired candidates as a set."""
    import portrait_appearance_screen as app

    if not rows:
        return []
    if len(rendered) != 15 or len(set(j for j, _, _ in rows)) != len(rows):
        raise ValueError("Expected 15 aligned renderings and unique candidate numbers")
    pilots = [patterns.patches(rendered[k]) for k in cover.VIEWS]
    anchor = shared.measure(screen, rendered[0])
    donor = rendered[14]
    proposals = {}
    for j, pic, scores in rows:
        if not 0 <= j < len(rendered) or not np.array_equal(pic, rendered[j]):
            raise ValueError("Unexpected selection")
        bad = unsupported(disagreement(pic, pilots))
        if np.any(bad):
            if j == 14:
                continue
            pic = repair(pic, donor, bad)
            if unsupported(disagreement(pic, pilots)).any():
                continue
            scores = shared.measure(screen, pic)
            if (not shared.supported(scores) or scores['mean'] < anchor['mean']-.06
                    or scores['correlation'] < anchor['correlation']-.08):
                continue
            scores['eye_adjusted'] = True
        proposals[j] = (j, pic, scores)
    test = app.atlas.difference_test({j: p for j, p, _ in proposals.values()}, infer, {})
    for size in range(len(proposals), 0, -1):
        groups = [g for g in combinations(proposals.values(), size)
                  if len(app._visible_subset(g)) == size
                  and all(test(a[0], b[0]) for a, b in combinations(g, 2))]
        if groups:
            return list(max(groups, key=lambda g: (sum(not s.get('eye_adjusted') for _, _, s in g),
                                                   sum(s['mean']+s['correlation'] for _, _, s in g))))
    return []


def adjust(screen, pictures, rows, infer):
    import portrait_appearance_screen as app

    base, _ = shared._guidance(screen)
    anchor = app.light.present(base, app.light.register(screen, pictures[0]))
    visible = {j: p for j, p, _ in rows}
    visible[0] = anchor
    for k in (*cover.VIEWS, 14):
        if k not in visible:
            pic = app.light.present(base, app.light.register(screen, pictures[k]))
            visible[k] = app.adapter.guard(pic, anchor, keep_contours=True)
    return review(screen, [visible.get(i) for i in range(len(pictures))], rows, infer)
