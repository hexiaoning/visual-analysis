"""Single-exposure local shape hypotheses for an aligned decoder prior."""
import cv2
import numpy as np
from portrait_line_motion_1064 import estimate
from portrait_native_alignment_1068 import shutter


def band(y):
    return cv2.GaussianBlur(y, (0, 0), 1.5) - cv2.GaussianBlur(y, (0, 0), 7.)


def modes(obs, template, vector, width, scales):
    """Fit a displacement for each opening, then retain plausible alternatives."""
    h, w = template.shape
    x, y = w//2, h//2
    target = band(obs)[y-36:y+36, x-width-8:x+width+8]
    if target.std() < .5:
        return [(0, 0, 1., 0.)]*2
    options = []
    for scale in scales:
        z = cv2.warpAffine(template, np.array([[1., 0., 0.], [0., scale, y*(1-scale)]]),
                           (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        scores = []
        for fraction in (0., .5, 1.):
            replay = cv2.filter2D(z, -1, shutter(vector*fraction, 0.))
            crop = band(replay)[y-28:y+28, x-width:x+width]
            if crop.std() >= .5:
                scores.append(cv2.matchTemplate(target, crop, cv2.TM_CCORR_NORMED))
        if scores:
            result = np.mean(scores, axis=0)
            dy, dx = np.unravel_index(result.argmax(), result.shape)
            options.append((int(dx)-8, int(dy)-8, scale, float(result[dy, dx])))
    if not options or max(v[3] for v in options) < .35:
        return [(0, 0, 1., 0.)]*2
    best = max(options, key=lambda v: v[3])
    alt = max((v for v in options if v[3] >= best[3]-.035),
              key=lambda v: (abs(v[2]-best[2]), v[3]))
    return [best, alt]


def views(raw, prior):
    for a in (raw, prior):
        if a.shape != (512, 512, 3) or a.dtype != np.uint8:
            raise ValueError("expected aligned 512px BGR8")
    motion = estimate(raw)
    gray = [cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype('f') for a in (raw, prior)]
    yy, xx = np.indices(raw.shape[:2], dtype='f')
    maps = [np.stack((xx, yy), axis=-1) for _ in range(2)]
    parts = []
    for x, y, width in ((192, 236, 48), (320, 236, 48), (256, 312, 40), (256, 374, 64)):
        scales = (1.,) if y == 312 else (.72, 1., 1.32)
        vector = np.asarray(motion[int(y > 280)][:2])
        patches = [a[y-96:y+96, x-112:x+112] for a in gray]
        choices = modes(*patches, vector, width, scales)
        parts.append(choices)
        radius = ((xx-x)/(width+20))**2 + ((yy-y)/46)**2
        weight = np.maximum(1-radius, 0.)**2
        for grid, (dx, dy, scale, _) in zip(maps, choices):
            grid[..., 0] -= weight*dx
            grid[..., 1] += weight*((yy-y-dy)/scale-(yy-y))
    return [prior] + [cv2.remap(prior, m, None, cv2.INTER_CUBIC) for m in maps], parts