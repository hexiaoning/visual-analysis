"""Generate reversible endpoint hypotheses from aligned training motion fields."""
import numpy as np

from portrait_lattice_warp909 import contour_gain, warp


def motion_modes(fields, count=4):
    """Learn unsigned displacement modes with implicit time reversal."""
    x = np.asarray(fields, dtype=np.float64)
    if (x.ndim != 4 or x.shape[1:] != (6, 6, 2) or not np.isfinite(x).all()
            or type(count) is not int or not 1 <= count <= min(len(x), 72)):
        raise ValueError("Expected finite 6x6 displacement fields")
    x = x.reshape(len(x), -1)
    # Limit leverage of fast motion without subtracting an arbitrary time direction.
    length = np.linalg.norm(x, axis=1)
    x = x * np.minimum(1., np.percentile(length, 90)/np.maximum(length, 1.e-8))[:, None]
    _, singular, modes = np.linalg.svd(x, full_matrices=False)
    if singular[count-1] < 1.e-6:
        raise ValueError("Insufficient independent motion")
    result = []
    for v in modes[:count]:
        if v[np.argmax(abs(v))] < 0:
            v = -v
        # Use half the high-percentile endpoint separation about the center.
        scale = .5*np.percentile(abs(x @ v), 95)
        result.append(np.pad((scale*v).reshape(6, 6, 2), ((1, 1), (1, 1), (0, 0)),
                             mode='edge').clip(-15, 15))
    return np.float32(result)


def endpoints(image, field):
    """Split a single input into two byte images whose average is exactly the input."""
    center = image.astype(np.int16)
    sharp = contour_gain(image, .6)
    a, b = (warp(sharp, field, s).astype(np.int16) for s in (1., -1.))
    limit = np.minimum(center, 255-center)
    change = np.rint((a-b)*.5).astype(np.int16).clip(-limit, limit)
    return (center+change).astype(np.uint8), (center-change).astype(np.uint8)


def trajectory(image, field):
    """Four ordered samples with one shared mean correction and exact byte replay."""
    sharp = contour_gain(image, .6)
    frames = np.stack([warp(sharp, field, s) for s in (-1., -1/3, 1/3, 1.)])
    total = 4*image.astype(np.int16)
    # Redistribute residual rounding and saturation error over all available frames.
    values = frames.astype(np.int16)
    for _ in range(4):
        residual = total-values.sum(axis=0, dtype=np.int16)
        room = np.where(residual >= 0, 255-values, values) > 0
        count = np.maximum(room.sum(axis=0, dtype=np.int16), 1)
        rank = np.cumsum(room, axis=0, dtype=np.int16)
        step = abs(residual)//count + (rank <= abs(residual)%count)
        values = (values+np.sign(residual)*step*room).clip(0, 255)
    if not np.array_equal(values.sum(axis=0), total):
        raise ArithmeticError("Incomplete shutter projection")
    return values.astype(np.uint8)
