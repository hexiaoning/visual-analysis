"""Evaluation only. Build same-observation counterexamples after candidate selection."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
import portrait_shape_statistics as shape
import portrait_texture_alignment as texture
from portrait_directed_coverage import directed_coverage
from portrait_shape_atlas import SCALES


def references(source, observation, points):
    """One real portrait plus four localized changes, projected to its block means."""
    if (not isinstance(observation, np.ndarray) or observation.dtype != np.uint8
            or observation.shape not in ((16, 16, 3), (32, 32, 3), (64, 64, 3), (128, 128, 3))):
        raise ValueError("Expected a square 16px, 32px, 64px or 128px BGR8 observation")
    camera = BlockMeanCamera(512 // len(observation))
    if source.shape != (512, 512, 3) or source.dtype != np.uint8 or not camera.contains(observation, source):
        raise ValueError("Source does not produce this observation")
    eyes, u, v, scale = shape.frame(points)
    y, x = np.indices((512, 512), dtype=np.float32)
    u, v = np.float32(u), np.float32(v)

    def region(origin, width, height):
        a, b = (x-float(origin[0]))/float(scale), (y-float(origin[1]))/float(scale)
        horizontal = a*u[0]+b*u[1]
        vertical = a*v[0]+b*v[1]
        weight = np.exp(-.5*((horizontal/width)**2+(vertical/height)**2))
        return horizontal, vertical, weight

    lids = np.zeros_like(x)
    for eye in eyes:
        _, h, w = region(eye, 24., 12.)
        lids += w*np.clip(h, -11., 11.)
    a, _, w = region(points[54], 28., 31.)
    nose = w*np.clip(a, -20., 20.)
    a, b, w = region((points[90]+points[94])*.5, 45., 19.)
    lips = w*np.clip(a, -29., 29.)
    changes = {
        'eyelids': (0., .68*lids),
        'nose': (-.45*nose, 0.),
        'mouth': (.28*lips, -.26*w*np.clip(b, -15., 15.)),
        'combined': (.40*nose-.23*lips, -.42*lids+6.5*w),
    }
    result = {'source': source}
    for key, (dx, dy) in changes.items():
        mx = x+float(scale)*(dx*u[0]+dy*v[0])
        my = y+float(scale)*(dx*u[1]+dy*v[1])
        draft = cv2.remap(source, np.float32(mx), np.float32(my), cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT101)
        pic = camera.project_smooth(observation, draft)
        if not camera.contains(observation, pic):
            raise ArithmeticError("Failed to recover original block means")
        if any(np.array_equal(pic, prev) for prev in result.values()):
            raise ValueError("Collapsed reference appearances")
        result[key] = pic
    return result


def evaluate(refs, pictures, positions, infer, groups):
    """Apply the same two relative tolerances to every complete candidate set."""
    if not refs or not pictures or not groups:
        raise ValueError("Missing evaluation data")
    keys = sorted(refs)
    targets = [refs[k] for k in keys]
    shapes = np.stack([shape.measurements(shape.locate(p, infer)) for p in targets])/SCALES
    observed = np.asarray(positions, dtype=np.float64)/SCALES
    if observed.shape != (len(pictures), 6) or not np.isfinite(observed).all():
        raise ValueError("Expected six finite measurements per candidate")
    local, radii = texture.compare(targets, pictures)
    pair = np.sqrt(np.mean((shapes[:, None]-shapes[None])**2, axis=-1))
    np.fill_diagonal(pair, np.inf)
    limits = np.stack([radii, pair.min(axis=1)*.5], axis=1)
    geometry = np.sqrt(np.mean((shapes[:, None]-observed[None])**2, axis=-1))
    errors = np.stack([local, geometry], axis=-1)
    result = {}
    for name, group in groups.items():
        ids = list(group)
        if not ids or len(set(ids)) != len(ids) or any(
                not isinstance(i, (int, np.integer)) or not 0 <= i < len(pictures) for i in ids):
            raise ValueError("Invalid candidate group")
        summary = directed_coverage(errors[:, ids], limits)
        summary['candidate_ids'] = [int(ids[i]) for i in summary['choices']]
        result[name] = summary
    return dict(keys=keys, limits=limits.tolist(), errors=errors.tolist(), groups=result)
