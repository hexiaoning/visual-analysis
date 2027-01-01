"""Estimate local exposure covariance from an observed crop and a sharp proposal."""
import cv2
import numpy as np


def endpoint_field(observed, estimate):
    """Fit the second-order blur expansion, then orient local principal axes."""
    if any(x.shape != (512, 512, 3) or x.dtype != np.uint8 for x in (observed, estimate)):
        raise ValueError("Expected aligned BGR8 images")

    def gray(x):
        y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
        return cv2.GaussianBlur(y, (0, 0), 2.5)

    y = gray(estimate)
    h = np.stack([cv2.Sobel(y, -1, dx, 2-dx, scale=scale)
                  for dx, scale in [(2, .125), (1, .25), (0, .125)]], axis=2)
    # E[f(x+s)]-f(x) = (Cxx*fxx+2*Cxy*fxy+Cyy*fyy)/2 to second order.
    x = h.reshape(16, 32, 16, 32, 3).transpose(0, 2, 1, 3, 4).reshape(16, 16, -1, 3)
    b = (gray(observed)-y).reshape(16, 32, 16, 32).transpose(0, 2, 1, 3).reshape(16, 16, -1, 1)
    xt = x.swapaxes(-2, -1)
    c = np.linalg.solve(xt@x+np.eye(3)*.45, xt@b)[..., 0]
    mat = c[..., [0, 1, 1, 2]].reshape(16, 16, 2, 2)
    vals, vec = np.linalg.eigh(mat)
    diff = (vals[..., 1]-vals[..., 0].clip(min=0)).clip(0., 18.)
    # Anchor sign to the dominant face direction. Exposure reversal remains free.
    axis = np.linalg.eigh(mat[5:13, 4:12].mean((0, 1)))[1][:, -1]
    ray = vec[..., -1]
    ray *= np.where(ray@axis < 0., -1., 1.)[..., None]
    velocity = ray*np.sqrt(3.*diff)[..., None]
    field = cv2.GaussianBlur(velocity, (5, 5), .8)
    field -= field[5:13, 4:12].mean((0, 1))
    return cv2.resize(field.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)


def endpoints(estimate, field, scale):
    """Add opposed motion components whose integer midpoint is exactly the estimate."""
    if (estimate.shape != (512, 512, 3) or estimate.dtype != np.uint8
            or field.shape != (512, 512, 2) or not np.isfinite(field).all()
            or not 0 <= scale <= 4):
        raise ValueError("Invalid portrait, field or motion scale")
    grid = np.indices((512, 512), dtype='f')[::-1].transpose(1, 2, 0)
    def sample(s):
        return cv2.remap(estimate, grid+field.astype('f')*s, None,
                         cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype('i')
    center = estimate.astype('i')
    bound = np.minimum(center, 255-center)
    delta = np.rint((sample(scale)-sample(-scale))*.5).clip(-bound, bound)
    return np.stack([center+delta, center-delta]).astype('uint8')
