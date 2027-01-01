"""Compress transitions along measured edge normals without moving flat regions."""
import cv2
import numpy as np

from portrait_pose_parts_1005 import regions
from portrait_curve_warp_1006 import landmarks


def normals(observation):
    if observation.shape != (512, 512, 3) or observation.dtype != np.uint8:
        raise ValueError("Expected a 512px BGR8 observation")
    gray = cv2.cvtColor(observation, cv2.COLOR_BGR2GRAY).astype('f')
    g = cv2.GaussianBlur(gray, (0, 0), 2.4)
    x, y = (cv2.Sobel(g, -1, i, 1-i, scale=.125) for i in (1, 0))
    # A structure tensor suppresses unstructured noise and corners.
    xx, xy, yy = (cv2.GaussianBlur(t, (0, 0), 3.) for t in (x*x, x*y, y*y))
    coherence = np.hypot(xx-yy, 2*xy)/(xx+yy+1.)
    length = np.sqrt(x*x+y*y+1.)
    u, v = x/length, y/length
    curvature = (u*u*cv2.Sobel(x, -1, 1, 0, scale=.125)
                 + 2*u*v*cv2.Sobel(x, -1, 0, 1, scale=.125)
                 + v*v*cv2.Sobel(y, -1, 0, 1, scale=.125))
    offset = -coherence*np.tanh(7.*curvature/length)
    return np.stack((u*offset, v*offset), axis=2)


def proposals(clean, anchor, priors, target):
    area = np.clip((2.25-regions(landmarks(target)).min(0))/1.55, 0., 1.)
    flow = normals(clean)*area[..., None]
    y, x = np.indices((512, 512), dtype='f')
    grid = np.stack((x, y), -1)
    result = []
    for j, image in enumerate([anchor, *priors]):
        amount = 1.8 if j == 0 else 2.6
        adjusted = cv2.remap(image, grid+amount*flow, None, cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT_101)
        result.append(adjusted)
    return result