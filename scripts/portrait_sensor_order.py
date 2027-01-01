"""Estimate detail before resampling the observed portrait to a canonical pose."""
import cv2
import numpy as np


def tiled_delta(luma, predict):
    """Keep input sampling phase across tiles and discard a 32-pixel halo."""
    if luma.ndim != 2 or luma.dtype != np.float32 or not luma.size:
        raise ValueError("Expected a nonempty float luminance plane")
    h, w = luma.shape
    padded = np.pad(luma, ((32, 32+(-h)%448), (32, 32+(-w)%448)), mode="edge")
    out = np.empty((5, h, w), 'f')
    for y in range(0, h, 448):
        for x in range(0, w, 448):
            tile = np.ascontiguousarray(padded[y:y+512, x:x+512])
            pred = predict(tile)
            if pred.shape != (5, 512, 512) or not np.isfinite(pred).all():
                raise ValueError("Expected five finite 512-square estimates")
            patch = out[:, y:y+448, x:x+448]
            patch[:] = (pred-tile)[:, 32:32+patch.shape[1], 32:32+patch.shape[2]]
    return out


def transport(image, affine, predict):
    """Resample the residual only. Do not add features outside the exposure."""
    m = np.asarray(affine, float)
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or not image.size
            or m.shape != (2, 3) or not np.isfinite(m).all()
            or abs(np.linalg.det(m[:, :2])) < 1.e-9):
        raise ValueError("Invalid observation or transform")
    box = np.float64([[0, 0], [511, 0], [0, 511], [511, 511]])
    points = cv2.transform(box[None], cv2.invertAffineTransform(m))[0]
    x, y = np.maximum(0, 2*np.floor((points.min(0)-36)/2)).astype(int)
    right, bottom = np.ceil(points.max(0)+37).astype(int)
    if x >= image.shape[1] or y >= image.shape[0] or right <= x or bottom <= y:
        raise ValueError("No overlap")
    local = np.ascontiguousarray(image[y:bottom, x:right])
    shift = m.copy()
    shift[:, 2] += m[:, :2] @ [x, y]
    u = cv2.cvtColor(local, cv2.COLOR_BGR2GRAY).astype('f')
    diff = tiled_delta(u, predict)
    valid = cv2.warpAffine(np.ones(u.shape, 'f'), shift, (512, 512)) == 1
    result = np.stack([cv2.warpAffine(q, shift, (512, 512), flags=cv2.INTER_CUBIC)
                       for q in diff])
    result[:, ~valid] = 0.
    return result, valid
