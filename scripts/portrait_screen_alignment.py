"""Recover face alignment on screen photographs without filtering the source data."""
import cv2
import numpy as np


def align_screen(image, detector):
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
    raise ValueError('No face could be aligned across the tested scales.')
