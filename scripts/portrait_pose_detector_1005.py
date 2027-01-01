"""Decode SCRFD landmarks directly in the common crop coordinate system."""
import cv2
import numpy as np
from restore_portrait_set import ANCHORS, session_run


def decode(outputs, transform):
    if len(outputs) != 9 or transform.shape != (2, 3) or not np.isfinite(transform).all():
        raise ValueError("Expected three SCRFD levels and finite coordinate map")
    valid = []
    for level, stride in enumerate((8, 16, 32)):
        scores = outputs[level].reshape(-1)
        points = outputs[6+level].reshape(-1, 5, 2)
        grid = 640//stride
        for j in np.flatnonzero(scores >= .32):
            xy = np.float32([(j//2) % grid, j//2//grid])
            v = cv2.transform(((xy+points[j])*stride)[None], transform)[0]
            error = np.linalg.norm(v-ANCHORS, axis=1)
            if (np.isfinite(v).all() and error.max() <= 100 and error.mean() < 58
                    and 55 <= np.linalg.norm(v[1]-v[0]) <= 210 and v[4, 0] > v[3, 0]):
                valid.append((float(scores[j]), v))
    return max(valid, key=lambda q: q[0], default=None)


def locate(net, image, transform):
    h, w = image.shape[:2]
    ratio = 640/max(h, w)
    canvas = np.zeros((640, 640, 3), 'uint8')
    resized = cv2.resize(image, (round(w*ratio), round(h*ratio)))
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    blob = cv2.dnn.blobFromImage(canvas, 1/128, mean=(127.5,)*3, swapRB=True)
    return decode(session_run(net, blob), transform@np.diag([1/ratio, 1/ratio, 1.]))


def crop_points(net, crop):
    if crop.shape != (512, 512, 3):
        raise ValueError("Expected an aligned face")
    view = cv2.copyMakeBorder(crop, 224, 224, 224, 224, cv2.BORDER_REPLICATE)
    return locate(net, view, np.float64([[1, 0, -224], [0, 1, -224]]))