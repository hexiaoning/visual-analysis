"""Optional eye-aperture alternative for already selected screen hypotheses."""
import cv2
import numpy as np

import portrait_screen_atlas as atlas
import portrait_shape_statistics as stats
import portrait_shared_appearance as shared


def _openings(points):
    stats.frame(points)
    values = []
    for start in (60, 68):
        eye = points[start:start+8]
        axis = eye[4]-eye[0]
        width = np.linalg.norm(axis)
        if not 25. < width < 90.:
            raise ValueError("Unreliable eye width")
        down = np.array([-axis[1], axis[0]])/width
        height = np.mean((eye[5:8]-eye[1:4])@down)
        values.append((height, width))
    return np.array(values, dtype=np.float64)


def _pair(pic, infer):
    p = stats.locate(pic, infer)
    scale = .74/.8
    matrix = cv2.getRotationMatrix2D((256., 306.), 0., scale)
    small = cv2.warpAffine(pic, matrix, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    q = stats.locate(small, infer)
    try:
        return p, np.stack([_openings(p), _openings(q)/scale])
    except ValueError:
        return p, None


def _gaps(pair):
    return np.diff(pair[:, :, 0]/pair[:, :, 1], axis=1).ravel()


def correction(pair):
    """Do not try to equalize a closed eye, a wink, or unstable landmarks."""
    if pair is None:
        return None
    h, w = pair.transpose(2, 0, 1)
    if (h.min() < 6. or np.ptp(h, axis=0).max() > 2.5
            or np.min(np.abs(h[:, 1]-h[:, 0])) < 4.5):
        return None
    gap = _gaps(pair)
    if gap[0]*gap[1] <= 0 or np.min(abs(gap)) < .10:
        return None
    # Only remove part of the difference. Cap the relative change per eye.
    change = gap.mean()*np.array([1., -1.])*.45*w.mean(0)
    return np.clip(change, -.35*h[0], .45*h[0])


def _warp(pic, points, dims, change):
    y, x = np.indices((512, 512), dtype=np.float32)
    coords = np.stack([x, y], axis=2)
    move = np.zeros_like(coords)
    for j, start in enumerate((60, 68)):
        eye = points[start:start+8]
        height, width = dims[j]
        u = (eye[4]-eye[0])/width
        down = np.array([-u[1], u[0]])
        local = coords-eye.mean(0)
        a, b = local@u, local@down
        radius = .5*(height+change[j])
        taper = np.clip((.75*width-abs(a))/(.40*width), 0., 1.)
        taper *= np.clip((radius+16.-abs(b))/16., 0., 1.)
        amount = .5*change[j]*np.clip(b/radius, -1., 1.)*taper*taper*(3.-2.*taper)
        move -= amount[..., None]*down
    sample = coords+move
    dy, dx = np.diff(sample, axis=0), np.diff(sample, axis=1)
    for a, b in ((dx[:-1], dy[:, :-1]), (dx[1:], dy[:, 1:])):
        det = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
        if det.min() < .55 or det.max() > 1.85:
            return None
    return cv2.remap(pic, sample, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def alternative(raw, selected, infer):
    """Offer a separately requested rendering. Keep original entries on failed checks."""
    original = {k: pic for k, pic, _ in selected}
    result = list(selected)
    for i, (k, pic, score) in enumerate(selected):
        points, pair = _pair(pic, infer)
        change = correction(pair)
        if change is None:
            continue
        candidate = _warp(pic, points, pair[0], change)
        if candidate is None:
            continue
        metrics = shared.measure(raw, candidate)
        if (not shared.supported(metrics) or metrics['mean'] < score['mean']-.02
                or metrics['correlation'] < score['correlation']-.02):
            continue
        new_points, after = _pair(candidate, infer)
        if after is None or not np.all(abs(_gaps(after)) < .8*abs(_gaps(pair))):
            continue
        updated = (k, candidate, dict(metrics, eye_adjusted=True))
        others = tuple(j for j in original if k != j)
        if atlas.select({**original, k: candidate}, others, {k: updated}, infer, 1, {k: new_points}):
            original[k] = candidate
            result[i] = updated
    return result
