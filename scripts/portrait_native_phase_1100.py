"""Single-exposure native-grid edge hypotheses using anisotropic diffusion and shock."""
import cv2
import numpy as np

from portrait_supported_crop import supported_crop


def smooth(y, sigma):
    return cv2.GaussianBlur(y, (0, 0), sigma)


def geometry(y, sigma):
    """Use a regularized structure tensor to distinguish edges and noise."""
    z = smooth(y, sigma)
    a, b = (cv2.Sobel(z, -1, i, 1-i, scale=.125) for i in (1, 0))
    xx, xy, yy = [smooth(q, sigma*1.7) for q in (a*a, a*b, b*b)]
    diff = xx-yy
    gap = np.sqrt(diff*diff+4*xy*xy+.0001)
    strength = np.clip((gap-.01)/(xx+yy+1.2), 0., 1.)
    return ((1.+diff/gap)*.5, xy/gap, (1.-diff/gap)*.5), strength


def directional(y, tensor):
    xx, xy, yy = tensor
    u, v = (cv2.Sobel(y, -1, i, 2-i, scale=.25) for i in (2, 0))
    d = cv2.Sobel(y, -1, 1, 1, scale=.25)
    normal = xx*u+2*xy*d+yy*v
    return normal, u+v-normal


def trajectories(y, sigma, steps=(2, 5, 9, 14)):
    if (y.ndim != 2 or y.dtype != np.uint8 or min(y.shape) < 32
            or not .5 <= sigma <= 4 or not steps or not all(type(s) is int for s in steps)
            or tuple(sorted(set(steps))) != tuple(steps) or steps[0] < 1 or steps[-1] > 32):
        raise ValueError("expected a native gray8 plane and increasing iteration counts")
    source = y.astype('f')
    tensor, strength = geometry(source, sigma)
    z = source.copy()
    result = []
    for step in range(1, steps[-1]+1):
        _, tangent = directional(z, tensor)
        curvature, _ = directional(smooth(z, sigma), tensor)
        # Upwind propagation uses a neighboring extremum as the maximum step.
        direction = np.tanh(curvature*1.8)
        high = cv2.dilate(z, None)-z
        low = cv2.erode(z, None)-z
        shock = np.where(direction > 0, low, high)*abs(direction)
        z += .13*tangent + .32*strength*shock
        z = np.clip(z, np.maximum(source-42., 0.), np.minimum(source+42., 255.))
        if step in steps:
            result.append(z-source)
    return np.stack(result)


def generate(frame, affine):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("expected BGR8 input")
    m = np.asarray(affine, dtype='d')
    if m.shape != (2, 3) or not np.isfinite(m).all() or abs(np.linalg.det(m[:, :2])) < 1.e-6:
        raise ValueError("invalid alignment")
    raw, valid = supported_crop(frame, m)
    alpha = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    alpha = np.minimum(1., alpha/16.)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pics = [raw]
    for sigma in (1., 2.):
        for delta in trajectories(gray, sigma):
            v = cv2.warpAffine(delta, m, (512, 512), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT_101)
            v = np.clip(v, -42., 42.)*alpha
            pics.append(np.clip(np.rint(raw+v[..., None]), 0, 255).astype('uint8'))
    return np.stack(pics)


def coherent(frame, affine):
    """Transfer bounded normal curvature only where the input supports a contour."""
    raw, valid = supported_crop(frame, affine)
    y = cv2.cvtColor(frame.astype('f'), cv2.COLOR_BGR2GRAY)
    tensor, strength = geometry(y, 1.45)
    alpha = np.minimum(1., cv2.distanceTransform((valid >= .999).astype('uint8'),
                                                 cv2.DIST_L2, 5)/16.)
    result = [raw]
    for diffusion in (3, 9):
        z = y.copy()
        for _ in range(diffusion):
            normal, tangent = directional(z, tensor)
            z += .16*(tangent+(1-strength)*normal)
        # Resolve wider transitions separately from thin ridges.
        fine = directional(smooth(z, .65), tensor)[0]
        wide = directional(smooth(z, 1.7), tensor)[0]
        for a, b in ((.75, .75), (1.5, 1.), (1., 3.), (2., 4.)):
            delta = z-y-strength*(a*fine+b*wide)
            mapped = cv2.warpAffine(delta, np.asarray(affine, dtype='d'), (512, 512),
                                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            result.append(np.rint(raw+(alpha*np.clip(mapped, -30., 30.))[..., None])
                          .clip(0, 255).astype('uint8'))
    return np.stack(result)