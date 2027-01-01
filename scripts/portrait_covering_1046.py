"""Protect a visible cool-colored lower-face covering from decoder edits."""
import cv2
import numpy as np


def covering(raw):
    if raw.dtype != np.uint8 or raw.shape != (512,512,3):
        raise ValueError('expected aligned BGR8 image')
    # A deliberately narrow detector for blue masks. Require a chroma step
    # across the cheeks, not merely an overall cool white balance.
    b, g, r = cv2.split(cv2.GaussianBlur(raw.astype('f'), (0,0), 5.))
    blue = np.minimum(b-r, 2.*(b-g))
    upper = np.median(blue[164:216, 156:356])
    lower = np.median(blue[304:388, 156:356])
    if lower < 12. or lower-upper < 18.:
        return np.zeros((512,512), 'f')
    region = (blue > max(6., upper+.35*(lower-upper))).astype('uint8')
    region[:200] = 0
    count, labels = cv2.connectedComponents(region)
    ids = labels[304:388,156:356]
    sizes = np.bincount(ids.ravel(), minlength=count)
    sizes[0] = 0
    if sizes.max() < .60*ids.size:
        return np.zeros((512,512), 'f')
    mask = (labels == sizes.argmax()).astype('f')
    mask = cv2.dilate(mask, np.ones((13,13), 'uint8'))
    return cv2.GaussianBlur(mask,(0,0),3.).clip(0.,1.)


def preserve(raw, pics):
    mask = covering(raw)[...,None]
    if not mask.any():
        return pics.copy()
    result = pics*(1.-mask)+raw*mask
    return np.rint(result).clip(0,255).astype('uint8')