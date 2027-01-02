"""Reference-side diagnostics only. Do not use sharp references at inference."""
import cv2
import numpy as np

from portrait_display_probes_1115 import gray, smooth


def shift_to_reference(candidate, reference):
    """Estimate a common integer shift from broad facial edges alone."""
    for pic in (candidate, reference):
        if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError('expected 512px BGR8')
    def broad(x):
        y = gray(x)
        return smooth(y, 3.)-smooth(y, 10.)
    target = broad(reference)[156:416, 108:404]
    patch = broad(candidate)[152:420, 104:408]
    scores = cv2.matchTemplate(patch, target, cv2.TM_CCOEFF_NORMED)
    if target.std() < 1. or patch.std() < 1. or scores.max() < .5:
        return candidate.copy(), (0, 0)
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    dx, dy = 4-int(x), 4-int(y)
    m = np.float32([[1., 0., dx], [0., 1., dy]])
    return cv2.warpAffine(candidate, m, (512, 512),
                          borderMode=cv2.BORDER_REFLECT_101), (dx, dy)


def local_errors(candidate, reference):
    """Measure the worst of two eye and one mouth gradient disagreements."""
    def features(x):
        y = smooth(gray(x), 2.5)
        return np.stack([cv2.Sobel(y, -1, j, 1-j) for j in (0, 1)], 2)
    a, b = features(candidate), features(reference)
    errors = []
    for u, v in ((193, 233), (319, 233), (256, 370)):
        rect = np.s_[v-32:v+32, u-50:u+50]
        x, y = a[rect], b[rect]
        errors.append(float(np.sqrt(((x-y)**2).sum()/((x*x+y*y).sum()+1.e-6))))
    return errors