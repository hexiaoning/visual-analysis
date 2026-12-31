"""Conditional detail transfer and reference-based detail diagnostics."""
import cv2
import numpy as np

RADII = (1., 2.5, 6.)


def pyramid(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected aligned 512px BGR8 crop")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    layers = [y] + [cv2.GaussianBlur(y, (0, 0), s) for s in RADII]
    return [a-b for a, b in zip(layers, layers[1:])]


def conditioned(raw, prior):
    """Partition pixels by input strength, detail agreement and gain."""
    def avg(x):
        return cv2.boxFilter(x, -1, (17, 17))
    for a, b in zip(pyramid(raw), pyramid(prior)):
        aa, bb = avg(a*a), avg(b*b)
        cosine = avg(a*b)/np.sqrt((aa+.04)*(bb+.04))
        cls = ((aa > 2).astype('i') + (aa > 16))*3 + (bb > aa) + (bb > 4*aa)
        cls = cls*4 + (cosine > 0) + (cosine > .4) + (cosine > .8)
        yield a, b, cls


def moments(raw, prior, references, mask):
    """Group sufficient statistics of observed, generated and target bands."""
    if mask.shape != (512, 512) or not np.any(mask) or len(references) != 4:
        raise ValueError("Expected measured pixels and four reference views")
    take = mask.astype(bool)
    truth = [pyramid(p) for p in references]
    out = np.zeros((3, 36, 3, 3))
    for level, (a, b, cls) in enumerate(conditioned(raw, prior)):
        ids = cls[take]
        for bands in truth:
            v = [a[take], b[take], bands[level][take]]
            for i in range(3):
                for j in range(i+1):
                    m = np.bincount(ids, v[i]*v[j], minlength=36)
                    out[level, :, i, j] += m
                    if i != j:
                        out[level, :, j, i] += m
    return out / (4*take.sum())


def fit(stats):
    """Least squares plus a second, contrast-matched set of coefficients."""
    if stats.shape != (3, 36, 3, 3) or not np.isfinite(stats).all():
        raise ValueError("Invalid training moments")
    gram = stats[..., :2, :2]
    cross = stats[..., :2, 2]
    scale = np.trace(gram, axis1=-2, axis2=-1)
    ridge = .002*scale + .0001*scale.sum(1, keepdims=True) + 1.e-8
    coef = np.linalg.solve(gram + ridge[..., None, None]*np.eye(2), cross[..., None])[..., 0]
    expected = np.einsum('...i,...ij,...j->...', coef, gram, coef)
    gain = np.sqrt(stats[..., 2, 2].clip(0)/(expected.clip(0)+1.e-8))
    return np.stack([coef, coef*gain.clip(1., 3.)[..., None]]).astype('f')


def render(raw, prior, coefficients):
    if coefficients.shape != (2, 3, 36, 2) or not np.isfinite(coefficients).all():
        raise ValueError("Invalid detail coefficients")
    delta = np.zeros((2, 512, 512), 'f')
    for level, (a, b, cls) in enumerate(conditioned(raw, prior)):
        for n in range(2):
            field = cv2.GaussianBlur(coefficients[n, level][cls], (7, 7), 1.2)
            delta[n] += (field[..., 0]-1)*a + field[..., 1]*b
    return np.rint(raw[None]+delta[..., None]).clip(0, 255).astype(np.uint8)


def agreement(proposals, references, mask):
    """Signed concordance to truth and relative RMS, per detail band."""
    if mask.shape != (512, 512) or not np.any(mask) or not len(references) or not len(proposals):
        raise ValueError("Missing reference, proposal or measured pixels")
    def matrix(images):
        return np.stack([[b[mask.astype(bool)] for b in pyramid(p)] for p in images], 1)
    p, t = matrix(proposals), matrix(references)
    aa = np.sum(p*p, -1)[:, :, None]
    bb = np.sum(t*t, -1)[:, None, :]
    return 2*(p @ t.swapaxes(1, 2))/(aa+bb+1.e-6), np.sqrt(aa/(bb+1.e-6))

def adaptive(raw, smooth, matched, score, slack=.015):
    """Choose the strongest predeclared mix within the input stability budget.

    The scoring callback sees only the input and the five proposed renderings.
    No monotonicity of the scores is assumed.
    """
    if not np.isfinite(slack) or not 0 <= slack <= 1:
        raise ValueError("Invalid stability budget")
    options = [smooth] + [cv2.addWeighted(smooth, 1-t, matched, t, 0)
                          for t in (.25, .5, .75)] + [matched]
    values = np.asarray(score(raw, options), dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError("Expected a finite score for each proposal")
    index = int(np.flatnonzero(values >= values.max()-slack)[-1])
    return options[index], index, values
