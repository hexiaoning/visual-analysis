"""Four-state luma correction and rendering in the original image grid."""
import numpy as np

from portrait_patch_motion import grid_patches, forward


def native_correction(observed, forecast, weights, stripe=64):
    """Predict before alignment, keeping filter context across stripe edges."""
    if type(stripe) is not int or stripe < 1 or observed.ndim != 2:
        raise ValueError("Expected a 2D input and positive stripe height")
    height, width = observed.shape
    if min(height, width) < 7 or forecast.shape != (4, height, width):
        raise ValueError("Expected four input-sized states")
    result = np.empty(forecast.shape, np.float32)
    for start in range(0, height, stripe):
        stop = min(start+stripe, height)
        rows, cols = np.mgrid[start:stop, :width]
        data, scale = grid_patches(observed, forecast, rows.ravel(), cols.ravel())
        delta = forward(data, weights)[2]
        if delta.shape != (data.shape[0], 4) or not np.isfinite(delta).all():
            raise ValueError("Expected four finite corrections")
        result[:, start:stop] = (delta*scale[:, None]).T.reshape(4, stop-start, width)
    return result


def render_native(image, change, spread=1.):
    """Keep chroma fixed, limiting each luma increment to available headroom."""
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or change.shape != (4, *image.shape[:2]) or not np.isfinite(change).all()
            or not 0. <= spread <= 3.):
        raise ValueError("Expected BGR8, four finite changes and valid spread")
    center = change.astype(np.float32).mean(0)
    delta = center+spread*(change-center)
    lower = -image.min(2).astype(np.float32)
    upper = 255.-image.max(2)
    delta = np.rint(np.clip(delta, lower, upper))
    return (image + delta[..., None]).astype(np.uint8)
