"""Recover face alignment on screen photographs without filtering the source data."""
import cv2
import numpy as np


def padded_transform(image, detector):
    """Return a transform and (score, view size) if two padded detections agree."""
    h, w = image.shape[:2]
    if not min(h, w) or max(h, w) > 1.5 * min(h, w):
        return None
    # Bound temporary memory even on full-resolution photographs.
    side = 512
    ratio = side / max(h, w)
    width, height = max(1, round(w*ratio)), max(1, round(h*ratio))
    down = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    votes = []
    for margin in (128, 256):
        view = cv2.copyMakeBorder(down, margin, margin, margin, margin,
                                  cv2.BORDER_CONSTANT, value=(114, 114, 114))
        try:
            _, info = detector(view)
        except ValueError as exc:
            if not str(exc).startswith("No face could be aligned"):
                raise
            return None
        score = float(info.get('score', 0.))
        if not np.isfinite(score) or score < .70:
            return None
        warp = np.asarray(info["source_to_face"], np.float64)
        if warp.shape != (2, 3) or not np.isfinite(warp).all():
            raise ValueError("Invalid padded detector transform")
        sx, sy = width / w, height / h
        source = np.array([[sx, 0., margin + .5*(sx-1.)],
                           [0., sy, margin + .5*(sy-1.)], [0., 0., 1.]])
        matrix = warp @ source
        scale = np.linalg.svd(matrix[:, :2], compute_uv=False) * max(h, w) / 512
        if (scale.min() < .8 or scale.max() > 1.2 or np.linalg.det(matrix[:, :2]) <= 0.
                or np.linalg.norm(matrix @ [w/2, h/2, 1.] - 256.) > 48.):
            return None
        votes.append((matrix, (score, list(view.shape[1::-1]))))
    # Test agreement away from the centre as well, to detect conflicting roll or scale.
    points = np.array([[.25*w, .75*w, .5*w], [.4*h, .4*h, .75*h], [1., 1., 1.]])
    if np.max(np.linalg.norm((votes[0][0]-votes[1][0]) @ points, axis=0)) > 20.:
        return None
    return max(votes, key=lambda pair: pair[1][0])


def align_screen(image, detector, *, allow_closeup=False):
    """Use smaller antialiased views for landmark search, then resample the original."""
    h, w = image.shape[:2]
    for longest in (None, 384, 256, 192, 128):
        if longest is None:
            view = image
        else:
            scale = longest / max(h, w)
            if scale >= 1.:
                continue
            size = max(1, round(w*scale)), max(1, round(h*scale))
            view = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        try:
            crop, info = detector(view)
        except ValueError as exc:
            if not str(exc).startswith('No face could be aligned'):
                raise
            continue
        if longest is None:
            return crop, dict(info, detection_size=[w, h])
        sy, sx = view.shape[0]/h, view.shape[1]/w
        resize = np.array([[sx, 0., .5*(sx-1.)], [0., sy, .5*(sy-1.)], [0., 0., 1.]])
        matrix = np.asarray(info['source_to_face']) @ resize
        crop = cv2.warpAffine(image, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        return crop, dict(info, source_to_face=matrix.tolist(), detection_size=list(size))
    if allow_closeup:
        found = padded_transform(image, detector)
        if found is not None:
            matrix, (score, size) = found
            crop = cv2.warpAffine(image, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
            return crop, dict(source_to_face=matrix.tolist(), score=score,
                              detection_size=size, padded=True)
    raise ValueError('No face could be aligned across the tested scales.')
