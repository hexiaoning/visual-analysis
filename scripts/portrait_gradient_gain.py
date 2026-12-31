"""Local contour controls for single-observation portrait proposals."""
import cv2
import numpy as np


def gain(aa, ab, bb, cosine):
    """Largest t in [0,1] keeping a+t*b within an angular cone around a.

    aa, ab and bb are local dot products. For absent base gradients there
    is no preferred direction, so leave the residual alone.
    """
    if not 0 < cosine < 1:
        raise ValueError("Expected cosine strictly between zero and one")
    if not all(np.isfinite(m).all() for m in (aa, ab, bb)):
        raise ValueError("Invalid gradient statistics")
    # t * norm(b_perp) <= tan(theta) * (norm(a) + t*b_parallel).
    crossing = np.sqrt(np.maximum(0., aa*bb-ab*ab)) * (cosine/np.sqrt(1.-cosine**2)) - ab
    return np.divide(aa, crossing, out=np.ones_like(crossing),
                     where=(aa > 0) & (crossing > aa))


def limit_detail(base, proposal, cosine=.84):
    """Damp broad residuals where they compete with observed edges.

    The cone constrains a local linear model before spatial interpolation,
    rounding and camera projection. It is not a bound on the final image.
    """
    for image in (base, proposal):
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected 512px BGR8 images")

    def gradient(x):
        y = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (0, 0), 1.6)
        return np.stack([cv2.Sobel(y, -1, i, 1-i) for i in (0, 1)], axis=2)

    def dot(x, y):
        return cv2.boxFilter((x*y).sum(axis=2), -1, (49, 49))

    b = base.astype(np.float32)
    diff = proposal.astype(np.float32) - b
    medium = cv2.GaussianBlur(diff, (0, 0), 1.1)
    u, v = gradient(b), gradient(medium)
    raw = gain(dot(u, u), dot(u, v), dot(v, v), cosine)
    field = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), 5.)
    combined = b + diff - (1.-field[:, :, None])*medium
    return np.rint(np.clip(combined, 0, 255)).astype(np.uint8)