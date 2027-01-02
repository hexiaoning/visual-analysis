"""Infer two exposure endpoints from a single observation and a motion library."""
import numpy as np
import cv2

from portrait_discrete_exposure_1073 import estimate


def learn(frames, valid):
    """Store only low-resolution relative displacements, never training pixels."""
    a, b = frames[1], frames[-1]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    field = (dis.calc(a, b, None)-dis.calc(b, a, None))*.5
    core = field[190:400, 128:384]
    field -= np.median(core.reshape(-1, 2), axis=0)
    field[valid < .999] = 0
    return cv2.resize(field, (32, 32), interpolation=cv2.INTER_AREA)


def expand(flow, size):
    flow = cv2.resize(flow, (size, size), interpolation=cv2.INTER_CUBIC)
    y, x = np.indices((size, size), dtype='f')*512/size
    radius = ((x-256)/188)**2+((y-284)/195)**2
    weight = np.clip((1.15-radius)*2, 0., 1.)
    return flow*(weight/np.maximum(1., np.linalg.norm(flow, axis=2)/24))[..., None]


def warp(pic, flow, t):
    y, x = np.indices(pic.shape[:2], dtype='f')
    flow = flow.astype(np.float32, copy=False)
    t = np.float32(t)
    return cv2.remap(pic, x+t*flow[..., 0], y+t*flow[..., 1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def select(raw, center, valid, library, span, *, trace=None):
    """Compare the seven-sample replay after adding each differential motion."""
    if (library.ndim != 4 or library.shape[1:] != (32, 32, 2) or not len(library)
            or not np.isfinite(library).all() or library.dtype != np.float32):
        raise ValueError('expected finite 32x32 motion fields')
    def shrink(pic):
        return cv2.resize(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f'),
                          (128, 128), interpolation=cv2.INTER_AREA)
    target, source = shrink(raw), shrink(center)
    common = cv2.resize(span, (128, 128))*.25
    mask = cv2.resize(valid.astype('f'), (128, 128), interpolation=cv2.INTER_AREA) >= .999
    region = mask[46:101, 32:96]
    if not region.any():
        raise ValueError('missing interior support')

    def error(delta):
        replay = sum(warp(source, common+delta, t) for t in np.linspace(-.5, .5, 7))/7
        e = replay-target
        local = e-cv2.GaussianBlur(e, (0, 0), 3.)
        return float(np.mean((abs(local)+.25*abs(e))[46:101, 32:96][region]))

    base = error(0.)
    best = (base, -1, 0.)
    for i, field in enumerate(library):
        small = expand(field, 128)*.25
        for sign in (-1., 1.):
            score = error(sign*small)
            if trace is not None:
                trace.append((score, i, sign))
            if score < best[0]:
                best = (score, i, sign)
    score, i, sign = best
    return expand(library[i], 512)*sign, dict(index=i, sign=sign, base=base, fitted=score)


def endpoints(raw, valid, centers, library):
    span = 2*estimate(raw, valid)[-1]
    field, report = select(raw, centers[1], valid, library, span)
    out = list(centers)
    for t in (-.5, .5):
        for center in centers:
            pic = warp(center, field, t)
            pic[valid < .999] = center[valid < .999]
            out.append(pic)
    return np.stack(out), report


def choose_endpoints(screen):
    """Allow a pair only at matched texture strength, with all original gates."""
    rows = screen["rows"]
    if len(rows) != 9:
        raise ValueError("expected three texture levels at three times")
    eligible = {j: r["eye"]+r["train"]+r["detector"] for j, r in enumerate(rows)
                if r["clear"] and min(r["eye"], r["train"]) >= .55 and r["detector"] >= .32}
    links = [(i, j) for i, j in screen["links"]
             if i in eligible and j in eligible and i % 3 == j % 3 and i // 3 != j // 3]
    if links:
        return list(max(links, key=lambda p: sum(eligible[j] for j in p)))
    if not eligible:
        return []
    # Avoid large extrapolations when neither endpoint can be distinguished.
    central = [i for i in eligible if i < 3]
    if central:
        best = max(central, key=lambda i: rows[i]["eye"]+rows[i]["train"])
        comparable = [i for i in eligible if i % 3 == best and
                      min(rows[i]["eye"], rows[i]["train"]) >=
                      min(rows[best]["eye"], rows[best]["train"])-.01]
        return [max(comparable, key=eligible.get)]
    return [max(eligible, key=eligible.get)]