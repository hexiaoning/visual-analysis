"""Single-exposure hypotheses with exact integer box-shutter replay."""
import cv2
import numpy as np


def project(source, proposals):
    """Center four predictions inside byte bounds, with exact per-channel sums."""
    if (source.dtype != np.uint8 or proposals.shape != (4, *source.shape)
            or not np.isfinite(proposals).all()):
        raise ValueError("Expected a byte observation and four finite predictions")
    v = proposals.astype('f')
    v -= v.mean(0)
    scale = np.minimum(1., np.minimum(source/np.maximum(-v.min(0), 1.e-6),
                                     (255-source)/np.maximum(v.max(0), 1.e-6)))
    q = source+v*scale
    # Cumulative rounding distributes fractions and preserves each sum.
    total = np.zeros_like(source, 'f')
    used = np.zeros_like(source, 'i')
    out = np.empty_like(v, dtype='uint8')
    for i in range(4):
        total += q[i]
        wanted = source.astype('i')*4-used
        value = np.rint(total).astype('i')-used
        value = np.clip(value, np.maximum(0, wanted-(3-i)*255), np.minimum(255, wanted))
        out[i] = value
        used += value
    return out


def motion(source, target):
    """Smooth backwards field from a proposed exposure into the observation."""
    def plane(a):
        if a.shape != (512, 512, 3) or a.dtype != np.uint8:
            raise ValueError("Expected 512px BGR8 portraits")
        gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = engine.calc(plane(target), plane(source), None)
    return 2.*cv2.resize(cv2.GaussianBlur(f, (0, 0), 4.), (512, 512))


def relative(flow):
    if flow.shape != (512, 512, 2) or not np.isfinite(flow).all():
        raise ValueError("Invalid flow")
    center = np.median(flow[180:408:4, 128:384:4].reshape(-1, 2), 0)
    return flow-center


def trajectory(source, priors):
    if len(priors) != 2:
        raise ValueError("Two single-image priors required")
    paths = []
    for pic in priors:
        f = relative(motion(source, pic))
        # Use local discrepancies to propose opposite exposure states.
        f *= np.minimum(1.5, 14./np.maximum(.01, np.linalg.norm(f, axis=2)))[..., None]
        paths.extend((f, -f))
    return np.stack(paths)


def generate(source, anchor, paths):
    if (paths.shape != (4, 512, 512, 2) or not np.isfinite(paths).all()
            or source.shape != (512, 512, 3) or anchor.shape != source.shape
            or anchor.dtype != np.uint8):
        raise ValueError("Expected four displacement fields and two BGR crops")
    y, x = np.indices((512, 512), dtype='f')
    frames = np.stack([cv2.remap(anchor, x+v[..., 0], y+v[..., 1],
                                cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
                       for v in paths.astype('f')])
    return project(source, frames)


def texture_states(raw, warped, priors):
    """Distribute prior detail across phases before enforcing the box shutter."""
    if (warped.shape != (4, *raw.shape) or len(priors) != 2
            or any(p.shape != raw.shape for p in priors)):
        raise ValueError("Expected four states and two aligned priors")
    def detail(p):
        y = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        return y-cv2.GaussianBlur(y, (0, 0), 2.8)
    a, b = (detail(p) for p in priors)
    # Opposing components cancel when all states are averaged.
    bands = np.stack((a, -a, b, -b))
    return project(raw, warped.astype('f')+.9*bands[..., None])


def travel(raw, anchor):
    """Fit a straight four-point shutter in pixel coordinates before alignment."""
    def band(pic):
        y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        return cv2.GaussianBlur(y, (0, 0), 1.)-cv2.GaussianBlur(y, (0, 0), 7.)
    target = band(raw)[180:420:3, 128:384:3]
    ref = band(anchor)
    best = np.inf
    for dx in range(7):
        for dy in range(-6 if dx else 0, 7):
            path = np.outer([-3, -1, 1, 3], [dx, dy])
            mean = sum(ref[180-y:420-y:3, 128-x:384-x:3] for x, y in path)*.25
            error = np.mean(np.abs(mean-target))
            if error < best:
                best, chosen = error, path
    return chosen


def camera_states(raw, anchor, fields):
    """Keep the camera-coordinate witnesses separate from the evaluation views."""
    path = travel(raw, anchor)
    yy, xx = np.indices(raw.shape[:2], dtype='f')
    states = []
    for field, (dx, dy) in zip(fields, path):
        # Cubic interpolation for the local motion, exact integer global shift.
        v = cv2.remap(anchor, xx+field[..., 0], yy+field[..., 1],
                      cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        states.append(cv2.remap(v, xx-float(dx), yy-float(dy), cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_REFLECT_101))
    witness = project(raw, np.stack(states))
    aligned = np.stack([cv2.remap(q, xx+float(x), yy+float(y), cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_REFLECT_101)
                        for q, (x, y) in zip(witness, path)])
    return path, witness, aligned