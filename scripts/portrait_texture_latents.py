"""Offline research on local texture alternatives for aligned area observations.

All outputs are hypotheses. Neither a direction nor exact replay establishes
that the original had facial hair or expression lines.
"""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import locate, frame

LAYERS = (0, 0, .1, .25, .45, .8, 1, 1, 1, 1, 1, 1, .85, .8, .65, .6)
LABELS = ('base', 'lower', 'upper', 'both')


def fit(codes, pairs):
    """Contrast manually marked positive and control portraits within the training split."""
    codes = np.asarray(codes, np.float32)
    if (codes.ndim != 3 or codes.shape[1:] != (16, 512) or
            not np.isfinite(codes).all() or len(pairs) != 2):
        raise ValueError("Expected finite W+ codes and two contrasts")
    directions = []
    for positive, control in pairs:
        groups = []
        for rows in (positive, control):
            ids = np.asarray(rows)
            if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) < 8
                    or ids.min() < 0 or ids.max() >= len(codes) or len(set(ids)) != len(ids)):
                raise ValueError("Invalid training indices")
            groups.append(codes[ids].mean(0))
        if set(positive).intersection(control):
            raise ValueError("Overlapping classes")
        directions.append(groups[0] - groups[1])
    return np.stack(directions) * np.float32(LAYERS)[None, :, None]


def masks(points):
    """Use the same projected baseline to locate both supports, excluding eyes and lips."""
    centers, along, down, scale = frame(points)
    points = np.asarray(points, float)
    y, x = np.indices((512, 512), dtype=np.float32)
    def oval(center, a, b):
        dx, dy = (x-center[0])/scale, (y-center[1])/scale
        radius = np.hypot((along[0]*dx+along[1]*dy)/a, (down[0]*dx+down[1]*dy)/b)
        t = np.clip((1.12-radius)/.36, 0, 1)
        return t*t*(3-2*t)
    lips = points[76:88].mean(0)
    mouth = np.ptp(points[76:88]@along)
    height = np.ptp(points[76:88]@down)
    lower = oval(lips+down*scale*24, 116, 81)
    lower *= 1-oval(lips, .54*mouth/scale, .53*height/scale+3)
    upper = oval(centers.mean(0)-down*scale*87, 119, 61)
    for c, sign in zip(centers, (-1, 1)):
        outer = oval(c+scale*(sign*along*41+down*14), 47, 40)
        upper = np.maximum(upper, outer*(1-oval(c, 37, 17)))
    lower *= 1-upper
    return np.float32([lower, upper])


def views(raw, guide, encode, decode, infer, directions):
    """Decode three times. Mix disjoint local changes and enforce integer block replay."""
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError("Expected BGR8 32px observation")
    vectors = np.asarray(directions, np.float32)
    if vectors.shape != (2, 16, 512) or not np.isfinite(vectors).all():
        raise ValueError("Invalid directions")
    camera = BlockMeanCamera(16)
    features = tuple(encode(guide))
    code = features[0]
    if code.shape != (1, 16, 512) or not np.isfinite(code).all():
        raise ValueError("Invalid base style")
    def render(w):
        out = decode((w,) + features[1:])
        if not isinstance(out, np.ndarray) or out.shape != (512, 512, 3) or out.dtype != np.uint8:
            raise ValueError("Invalid decoder output")
        return out.copy()

    def project(draft):
        cost = float(np.sqrt(np.mean((camera.forward(draft).astype('f')-raw)**2)))
        pic = camera.project_smooth(raw, draft)
        if not camera.contains(raw, pic):
            raise ArithmeticError("Block mismatch")
        return pic, cost

    origin = render(code)
    baseline, error = project(origin)
    yield LABELS[0], baseline, error
    try:
        regions = masks(locate(baseline, infer))
    except ValueError:
        return
    base = origin.astype(np.float32)
    changes = []
    seen = [baseline]
    for v, strength, region in zip(vectors, (2.4, 2.1), regions):
        changes.append(region[:, :, None]*(render(code+strength*v)-base))
    for name, delta in zip(LABELS[1:], (*changes, sum(changes))):
        pic, cost = project(np.clip(np.rint(base+delta), 0, 255).astype('u1'))
        if all(not np.array_equal(pic, p) for p in seen):
            seen.append(pic)
            yield name, pic, cost
