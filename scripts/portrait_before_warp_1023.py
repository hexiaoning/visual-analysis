"""Recover shutter samples on the input raster before face alignment."""
import cv2
import numpy as np

from portrait_joint_shutter_1021 import predict
from portrait_supported_crop import supported_crop
from portrait_guided_phase import edge_strength
from portrait_echo_1008 import fit
from portrait_retain_anchor import distinct_views
from portrait_aligned_novelty_1020 import prune


def channels(frame):
    if frame.dtype != np.uint8 or frame.shape != (448, 448, 3):
        raise ValueError("Expected a native BGR8 crop of 448x448")
    y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype('f')
    return np.stack([y, 3.*(y-cv2.blur(y, (3, 3), borderType=cv2.BORDER_CONSTANT))])


def restore(frame, net):
    """The only image input is a single blurred crop, in sensor coordinates."""
    x = channels(frame)
    z = predict(x, net)
    if z.shape != (3, 448, 448) or not np.isfinite(z).all():
        raise ValueError("Expected three finite exposure predictions")
    y, u = np.indices(x.shape[1:], dtype='f')
    mask = np.clip(np.minimum.reduce((y, u, 447-y, 447-u))/20., 0., 1.)
    results = []
    for row in z:
        residual = row-x[0]
        delta = residual-cv2.GaussianBlur(residual, (0, 0), 8.)
        a = frame.astype('f')+(mask*delta)[..., None]
        results.append(np.clip(np.rint(a), 0, 255).astype('uint8'))
    return results


def infer(frame, matrix, net, detect):
    """Use only the source-derived affine transform. Return indices into the bank."""
    raw = supported_crop(frame, matrix)[0]
    pics = [supported_crop(p, matrix)[0] for p in restore(frame, net)]
    replay = [fit(raw, p) for p in pics]
    edges = [float(edge_strength(p)) for p in pics]
    scores = [float(detect(p)) for p in pics]
    base = float(edge_strength(raw))
    eligible = [e >= base and d >= .32 and min(r['eye'], r['train']) >= .55
                for e, d, r in zip(edges, scores, replay)]
    different = distinct_views(pics, raw)
    kept = []
    for j in (0, 2, 1) if eligible[0] and eligible[2] and different(0, 2) else (1, 0, 2):
        if eligible[j] and all(different(i, j) for i in kept):
            kept.append(j)
    return pics, dict(ids=prune(pics, kept), eligible=eligible, edge=edges,
                      eye=[r['eye'] for r in replay], detection=scores, input_edge=base)


def locate_native(image, align):
    """Retry detection on a smoothed view, always crop the original pixels."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 448:
        raise ValueError("Expected BGR8 frame at least 448 pixels on each side")
    a = align(image)
    if a is None:
        for margin in (0, 180, 360):
            view = cv2.copyMakeBorder(cv2.GaussianBlur(image, (0, 0), 1.8), margin, margin,
                                      margin, margin, cv2.BORDER_REPLICATE)
            a = align(view)
            if a is not None:
                m = a[0].copy()
                m[:, 2] += m[:, :2] @ np.array([margin, margin])
                a = m, a[1]
                break
    if a is None:
        return None
    matrix = a[0].copy()
    center = cv2.invertAffineTransform(matrix) @ np.array([256, 256, 1.])
    x, y = np.clip(np.round(center-224).astype(int), 0, np.array(image.shape[:2][::-1])-448)
    matrix[:, 2] += matrix[:, :2] @ np.array([x, y])
    return image[y:y+448, x:x+448], matrix


def portrait(image, align, net, detect, decode):
    """Produce a filtered gallery from one full frame and offline model callbacks."""
    from portrait_camera_979 import screen_route, condition
    location = locate_native(image, align)
    if location is None:
        return [], dict(ids=[], reason='no face')
    crop, matrix = location
    source, _, screen = screen_route(crop)
    raw = supported_crop(source, matrix)[0]
    bank = [supported_crop(p, matrix)[0] for p in restore(source, net)]
    pics = [decode(condition(raw, False)), decode(condition(bank[1], False)),
            decode(condition(bank[0], True)),
            cv2.flip(decode(cv2.flip(condition(bank[2], True), 1)), 1)]
    edge = [float(edge_strength(p)) for p in pics]
    scores = [float(detect(p)) for p in pics]
    replay = [fit(raw, p) for p in pics]
    eligible = [d >= .32 and e >= .9*edge[0] and min(r['eye'], r['train']) >= .55
                for d, e, r in zip(scores, edge, replay)]
    different = distinct_views(pics, raw)
    kept = []
    for j in sorted(range(4), key=lambda j: replay[j]['eye'], reverse=True):
        if eligible[j] and all(different(i, j) for i in kept):
            kept.append(j)
    return pics, dict(ids=prune(pics, kept), screen=bool(screen), edge=edge,
                      eye=[r['eye'] for r in replay], detection=scores, eligible=eligible)


def supported_detail(estimate, generated):
    """Restore measured edge phase and borrow contrast, limiting the local gain."""
    def gray(pic):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError('Expected aligned BGR8 crops')
        return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')

    def blur(x, radius):
        return cv2.GaussianBlur(x, (0, 0), radius)

    x, y = gray(estimate), gray(generated)
    mixed = np.zeros_like(x)
    for radius in (1., 2.5, 6., 14.):
        a, b = blur(x, radius), blur(y, radius)
        u, v = x-a, y-b
        ux, vy = [cv2.boxFilter(t*t, -1, (35, 35)) for t in (u, v)]
        gain = np.clip(np.sqrt((vy+1.)/(ux+1.)), 1., 2.)
        support = ux/(ux+.25)
        alpha = .9*support
        mixed += alpha*(gain*u-v)
        x, y = a, b
    yy, xx = np.indices(x.shape, dtype='f')
    opacity = np.clip(np.minimum.reduce((xx-52, 460-xx, yy-80, 484-yy))/64., 0., 1.)
    return np.clip(np.rint(generated.astype('f')+(opacity*mixed)[..., None]), 0, 255).astype('uint8')


def prefer_sensor(native, previous, *, max_gain=4/3, min_eye=.99):
    """Use conservative native corrections only for an unambiguous single output."""
    if len(previous['ids']) != 1 or len(native['ids']) != 1:
        return False
    j = native['ids'][0]
    if j != 1 or not native['eligible'][j]:
        return False
    base = native['input_edge']
    return bool(0 < base <= native['edge'][j] <= max_gain*base
                and min_eye <= native['eye'][j] <= 1.)


def route(frame, matrix, net, detect, previous):
    """The previous callback takes the aligned observation only."""
    raw = supported_crop(frame, matrix)[0]
    old, record = previous(raw)
    if len(record['ids']) == 1:
        pics, native = infer(frame, matrix, net, detect)
        if prefer_sensor(native, record):
            return pics, dict(native, source='sensor')
    return old, dict(record, source='aligned')