"""Add locally distinct shape hypotheses to a full-resolution photograph."""
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_repeatable_motion as motion
import portrait_shape_atlas as atlas
import portrait_shape_statistics as statistics
import portrait_shared_appearance as shared


def repeated_change(first, second):
    """Require consistent movement of two facial regions or a large one in one region."""
    if first is None or second is None:
        return False
    delta = (np.asarray(first)-np.asarray(second))/atlas.SCALES
    if delta.shape != (2, 6) or not np.isfinite(delta).all():
        raise ValueError("Expected two measurements of six features")
    stable = np.where(delta[0]*delta[1] > 0., np.abs(delta).min(axis=0), 0.)
    # Brow position alone is sensitive to the hairline. Count all lips together.
    regions = np.array([stable[0], stable[2], max(stable[3:])])
    return bool(np.count_nonzero(regions >= 1.) >= 2 or regions.max() >= 1.75)


def explore(raw, proxy, existing, infer, model, limit=4):
    """Keep the supplied views unchanged and test every addition after rendering."""
    if infer is None or not isinstance(limit, int) or not 1 <= limit <= 6:
        raise ValueError("Expected a landmark model and an expansion limit of 1 to 6")
    pictures = {k: image for k, image, _ in existing}
    if len(pictures) != len(existing):
        raise ValueError("Duplicate anchor key")
    if not pictures:
        return []
    fixed = tuple(pictures)
    options = {}
    landmarks = {}
    for k in fixed:
        center = pictures[k]
        pts = statistics.locate(center, infer)
        try:
            statistics.frame(pts)
        except ValueError:
            continue
        landmarks[k] = pts
        source = shared.measure(raw, center)
        for j, (image, _, _) in enumerate(atlas.variants(proxy, center, pts, model, exact=False)):
            metrics = shared.measure(raw, image)
            if (not shared.supported(metrics) or metrics['mean'] < source['mean']-.06
                    or metrics['correlation'] < source['correlation']-.08):
                continue
            key = 100+10*(k+1)+j
            if key in pictures:
                raise ValueError("Overlapping shape key")
            pictures[key] = image
            options[key] = (key, image, dict(metrics, joint=True))
    return select(pictures, fixed, options, infer, limit, landmarks)


def difference_test(pictures, infer, landmarks):
    """Reuse the same visible and two-scale shape tests for any screening order."""
    visual = patterns.supplement(pictures, motion.signatures(pictures, None))

    @lru_cache(maxsize=None)
    def shape(k):
        image = pictures[k]
        pts = landmarks[k] if k in landmarks else statistics.locate(image, infer)
        transform = cv2.getRotationMatrix2D((256., 306.), 0., .74/.8)
        reduced = cv2.warpAffine(image, transform, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        check = statistics.locate(reduced, infer)
        try:
            return np.stack([statistics.measurements(p) for p in (pts, check)])
        except ValueError:
            return None

    def different(j, k):
        return visual(j, k) and repeated_change(shape(j), shape(k))

    return different


def select(pictures, fixed, options, infer, limit, landmarks, *, prefer_families=True):
    """Check visible differences against the full set of already chosen faces."""
    if not options:
        return []
    different = difference_test(pictures, infer, landmarks)
    pool = [j for j in options if all(different(j, k) for k in fixed)]
    conflict = {(j, k) for j, k in combinations(pool, 2) if not different(j, k)}

    def score(group):
        support = sum(options[j][2]['correlation']+options[j][2]['min'] for j in group)
        return (len({j//10 for j in group}) if prefer_families else 0), support

    for count in range(min(limit, len(pool)), 0, -1):
        choices = (g for g in combinations(pool, count)
                   if not any(pair in conflict for pair in combinations(g, 2)))
        group = max(choices, key=score, default=None)
        if group is not None:
            return [options[j] for j in group]
    return []
