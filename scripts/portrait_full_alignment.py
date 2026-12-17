"""Recheck a failed face crop without switching to another detected person."""
import cv2
import numpy as np

import portrait_shared_appearance as shared


def aligned(image, detect):
    crop, info = shared.align_screen(image, detect, allow_closeup=True)
    if shared.face_confirmed(crop, detect):
        return crop
    # Aliasing can move the first five-point fit enough to fail re-detection.
    # Try the remaining antialiased views but verify the actual full-size crop.
    height, width = image.shape[:2]
    original = np.vstack((info['source_to_face'], [0., 0., 1.]))
    if not np.isfinite(original).all() or np.linalg.det(original) <= 0.:
        raise ValueError('Invalid initial alignment')
    points = np.array([[256., 256., 1.], [188., 240., 1.], [322., 240., 1.], [256., 370., 1.]])
    source = points @ np.linalg.inv(original).T
    for side in (128, 192, 256, 384):
        ratio = side/max(height, width)
        if ratio >= 1.:
            continue
        size = max(1, round(width*ratio)), max(1, round(height*ratio))
        if list(size) == info.get('detection_size'):
            continue
        try:
            _, result = detect(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
        except ValueError as exc:
            if str(exc).startswith("No face could be aligned"):
                continue
            raise
        x, y = size[0]/width, size[1]/height
        scale = np.array([[x, 0., .5*(x-1.)], [0., y, .5*(y-1.)], [0., 0., 1.]])
        matrix = np.asarray(result['source_to_face'], dtype=float) @ scale
        if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            raise ValueError('Invalid retry alignment')
        if np.linalg.norm(source @ matrix.T-points[:, :2], axis=1).max() > 30.:
            continue
        retry = cv2.warpAffine(image, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        if shared.face_confirmed(retry, detect):
            return retry
    raise ValueError('Unconfirmed face')
