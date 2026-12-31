"""Keep a low-frequency portrait anchor while redistributing predicted detail."""
import cv2
import numpy as np

from portrait_conditional_detail import conditioned


def allocate(raw, prior, coefficients):
    """Apply fixed levels of the contrast correction independently per band."""
    if coefficients.shape != (2, 3, 36, 2) or not np.isfinite(coefficients).all():
        raise ValueError("Expected fitted and contrast-corrected weights")
    delta = np.zeros((2, 3, 512, 512), 'f')
    for level, (a, b, cls) in enumerate(conditioned(raw, prior)):
        for n in (0, 1):
            field = cv2.GaussianBlur(coefficients[n, level][cls], (7, 7), 1.2)
            delta[n, level] = (field[..., 0]-1)*a+field[..., 1]*b
    out = []
    for ratios in ((1, 1, 1), (1, 1, 0), (1.5, 1, 0), (1.5, .7, .4),
                   (2, 1, .5), (1, .5, .5), (1.5, 1.5, 1)):
        correction = np.zeros(raw.shape[:2], 'f')
        for j, factor in enumerate(ratios):
            lo, hi = delta[:, j]
            correction += hi if factor == 1 else lo+factor*(hi-lo)
        out.append(np.rint(raw+correction[..., None]).clip(0, 255).astype('uint8'))
    return np.stack(out)


def anchor_detail(raw, generated):
    """Align coarse facial edges, then blend finer detail from the sharper view."""
    if any(p.shape != (512, 512, 3) or p.dtype != np.uint8 for p in (raw, generated)):
        raise ValueError("Expected two aligned 512px BGR byte images")

    def edges(p):
        gray = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        g = cv2.GaussianBlur(gray, (0, 0), 2.5)-cv2.GaussianBlur(gray, (0, 0), 10.)
        return g/np.sqrt(4+cv2.boxFilter(g*g, -1, (19, 19)))

    x, y = edges(raw), edges(generated)
    field = np.zeros((16, 16, 2), 'f')
    for j in range(2, 14):
        for i in range(2, 14):
            u, v = 32*i+16, 32*j+16
            patch = x[v-24:v+24, u-24:u+24]
            region = y[v-36:v+36, u-36:u+36]
            scores = cv2.matchTemplate(region, patch, cv2.TM_CCORR_NORMED)
            # Confidence shrinks the shift in smooth or ambiguous regions.
            w = np.maximum(scores-.30, 0.)**4
            axis = np.arange(-12, 13, dtype='f')
            field[j, i] = (w.sum(0)@axis, w.sum(1)@axis)
            field[j, i] /= w.sum()+.1
    dx, dy = cv2.resize(field, (512, 512), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
    v, u = np.mgrid[:512, :512].astype('f')
    shifted = cv2.remap(generated, u+dx, v+dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    reference = raw.astype('f')
    residual = shifted.astype('f')-reference
    out = [shifted]
    for sigma in (1.4, 3., 6.):
        detail = residual-cv2.GaussianBlur(residual, (0, 0), sigma)
        out.append(np.rint(reference+detail).clip(0, 255).astype('uint8'))
    return np.stack(out)
