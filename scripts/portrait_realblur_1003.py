"""Single-frame native tile and residual mapping for the RealBlur-J experiment."""
import cv2
import numpy as np


def tile_input(image, matrix):
    if (image.ndim != 3 or image.dtype != np.uint8 or image.shape[2] != 3
            or matrix.shape != (2, 3) or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix[:, :2])) < 1e-6):
        raise ValueError("Expected a byte BGR image and invertible alignment")
    inv = cv2.invertAffineTransform(matrix.astype(float))
    center = inv@np.array([256., 288., 1.])
    # Keep original sampling for small faces and cover all features on larger ones.
    size = max(256, int(np.ceil(352.*np.linalg.norm(inv[:, 0]))))
    x, y = np.rint(center-size/2).astype(int)
    scale = size/256.
    src = np.array([[scale, 0., x+(scale-1.)/2], [0., scale, y+(scale-1.)/2]])
    if size > 2048:
        raise ValueError("Unsupported crop size")
    patch = cv2.warpAffine(image, np.float64([[1, 0, -x], [0, 1, -y]]),
                           (size, size), borderMode=cv2.BORDER_REFLECT_101)
    return cv2.resize(patch, (256, 256), interpolation=cv2.INTER_AREA), matrix@np.vstack((src, [0, 0, 1]))


def render(raw, patch, stages, transform):
    if (raw.shape != (512, 512, 3) or patch.shape != (256, 256, 3)
            or stages.shape != (3, 256, 256, 3) or not np.isfinite(stages).all()):
        raise ValueError("Invalid crop or stage outputs")
    ramp = np.minimum(1., np.minimum(np.arange(256), np.arange(255, -1, -1))/16.)
    window = np.outer(ramp, ramp).astype('f')
    delta = [cv2.warpAffine((p-patch.astype('f'))*window[..., None], transform,
                            (512, 512), flags=cv2.INTER_CUBIC) for p in stages]
    return np.stack([np.rint(raw+d).clip(0, 255).astype('uint8') for d in delta])


def transfer(stages, fused):
    """Keep broad structure from stage two, overlay the fusion's finest bands."""
    if (stages.shape != (3, 512, 512, 3) or stages.dtype != np.uint8
            or fused.shape != stages.shape[1:] or fused.dtype != np.uint8):
        raise ValueError("Expected three byte stages and one fused image")
    base = stages[1].astype('f')
    delta = fused.astype('f')-base
    return np.stack([np.rint(base+delta-cv2.GaussianBlur(delta, (0, 0), sigma))
                     .clip(0, 255).astype('uint8') for sigma in (.7, 1.2, 1.8, 2.5)])