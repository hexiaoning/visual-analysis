"""Compare complementary single-frame priors after detail and tone correction."""
import cv2
import numpy as np

from portrait_camera_979 import screen_route, pixels
from portrait_curve_warp_1006 import warp
from portrait_echo_1008 import fit
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views
from portrait_ridge_1013 import variants, blur


def tone(clean, image):
    """Correct broad color and supported local contrasts, retaining fine edges."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (clean, image)):
        raise ValueError("Expected 512px BGR images")
    src, y = [p.astype('f') for p in (clean, image)]
    # Reserve the finest band for the signed ridge reconstruction.
    base = blur(y, 3.)
    obs = blur(src, 3.)
    lo = blur(obs-base, 12.)
    a, b = [(v-blur(v, 12.)).mean(2) for v in (obs, base)]
    cov = blur(a*b, 6.)
    var = blur(b*b, 6.)
    # Account for attenuation in moving exposures without dividing by flat areas.
    slope = np.clip((cov+9.)/(var+9.), .65, 1.25)
    residual = a-slope*b
    shared = np.clip(cov/np.sqrt((var+4.)*(blur(a*a, 6.)+4.)), 0., 1.)
    mid = (slope-1.)*b+.7*shared*np.clip(residual, -25., 25.)
    return pixels(y+.85*lo+mid[..., None])


def with_padding(detect, net):
    """Retry missed tight crops with SCRFD at a second scale and check landmark positions."""
    from portrait_pose_detector_1005 import crop_points

    def run(image):
        score = float(detect(image))
        if score >= .32:
            return score
        found = crop_points(net, image)
        return float(found[0]) if found is not None else score
    return run


def select(images, clean, anchor, detect):
    if len(images) != 2:
        raise ValueError("Expected two independent proposals")
    records = [fit(clean, p) for p in images]
    edges = [float(edge_strength(p)) for p in images]
    detection = [float(detect(p)) for p in images]
    floor = float(edge_strength(anchor))
    distinct = distinct_views(images, clean)(0, 1)
    eligible = [detection[j] >= .32 and edges[j] >= floor and
                r['eye'] >= .55 and r['train'] >= .55 for j, r in enumerate(records)]
    kept = [j for j in range(2) if eligible[j]]
    if len(kept) == 2 and not distinct:
        kept.pop()
    return dict(ids=kept, eligible=eligible, edge=edges, floor=floor, detect=detection,
                distinct=distinct, replay=records)


def prefer_generated(record, first_slot):
    """A fallback image is not an independent appearance."""
    if first_slot == 1 and record['eligible'][1]:
        return dict(record, ids=[1])
    return record


def generate(raw, bank, points, selected, detect):
    clean, _, screen = screen_route(raw)
    if not selected or any(k not in (1, 2, 3, 4, 5) for k in selected):
        raise ValueError("Invalid retained indices")
    first = selected[0]
    second = selected[1] if len(selected) > 1 else (3 if first in (1, 2, 4) else 2)
    if first != 1 and first % 2 == second % 2:
        raise ValueError("Duplicate source")
    pics = []
    for j in (first, second):
        base = bank[j] if j < 4 else warp(bank[j-2], points[j-2], .5*(points[0]+points[1]))
        pics.append(variants(clean, base, screen=screen)[2])
    adjusted = [tone(clean, p) for p in pics]
    groups = [select(x, clean, bank[1], detect) for x in (pics, adjusted)]
    groups[0] = prefer_generated(groups[0], first)
    return np.stack(pics+adjusted), dict(groups=groups, screen=bool(screen), slots=[first, second])