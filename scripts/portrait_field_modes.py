"""Transfer empirical spatial filter covariance to a single aligned portrait."""
import cv2
import numpy as np

SIDE = 10
STEP = 12
AREA = np.s_[48:168, 36:156]
OFFSETS = [(dy*r, dx*r) for r in (1, 3)
           for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def _design(gray):
    if gray.shape != (192, 192) or not np.isfinite(gray).all():
        raise ValueError("Expected finite 192px luminance")
    y = gray.astype(np.float32)
    return np.stack([np.roll(y, d, axis=(0, 1))-y for d in OFFSETS], axis=-1)


def _tiles(array):
    return np.stack([array[y-6:y+18, x-6:x+18].reshape(576, -1)
                     for y in range(48, 168, STEP) for x in range(36, 156, STEP)])


def fit_field(gray, frames):
    """Fit frame-dependent spatial filters after removing bulk motion."""
    if frames.shape != (4, 192, 192) or not np.isfinite(frames).all():
        raise ValueError("Expected four finite training frames")
    design = _tiles(_design(gray))
    x = gray.astype('f')
    def align(frame):
        frame = frame.astype('f')
        _, _, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(
            frame[38:178, 26:166], x[AREA], cv2.TM_CCOEFF_NORMED))
        if min(u, v, 20-u, 20-v) == 0:
            return frame
        return np.roll(frame, (10-v, 10-u), axis=(0, 1))

    residual = _tiles(np.stack([align(f)-x for f in frames], axis=-1))
    w = np.hanning(26)[1:-1]
    weight = np.outer(w, w).reshape(1, -1, 1).astype('f')
    trans = (design*weight).transpose(0, 2, 1)
    gram = trans @ design
    ridge = (400 + .02*np.trace(gram, axis1=1, axis2=2))[:, None, None]
    coeff = np.linalg.solve(gram + ridge*np.eye(16, dtype='f'), trans @ residual)
    return coeff.transpose(2, 0, 1).reshape(4, SIDE, SIDE, 16)


def modes(gray, fields, count=4):
    """Diagonalize predicted differences on this face, not coefficient space.

    Each sequence is centered separately. Rescale each eigenimage to the
    90th percentile of observed within-exposure peak projections.
    """
    if (fields.ndim != 5 or fields.shape[1:] != (4, SIDE, SIDE, 16)
            or not np.isfinite(fields).all() or not 1 <= count <= min(16, 3*len(fields))):
        raise ValueError("Expected complete four-frame filter fields")
    design = _design(gray)[AREA]
    mean = fields.mean((0, 1))
    residuals = (fields-fields.mean(1, keepdims=True)).reshape(-1, 1600)
    # Four samples per tile axis. Interpolate filters before applying them.
    sample = design[1::3, 1::3]
    stencil = cv2.resize(np.eye(100, dtype='f').reshape(10, 10, 100),
                         (40, 40), interpolation=cv2.INTER_LINEAR)
    operator = (stencil[..., None]*sample[:, :, None, :]).reshape(1600, 1600)
    predicted = residuals @ operator.T
    values, u = np.linalg.eigh(predicted @ predicted.T)
    s = np.sqrt(np.maximum(values[::-1], 0))
    weights = u[:, :-count-1:-1].T
    radius = np.quantile(np.abs(weights).reshape(count, -1, 4).max(-1), .9, axis=1)
    response = ((weights @ residuals)*radius[:, None]).reshape(count, 10, 10, 16)
    response[s[:count] <= max(1.e-5, s[0]*1.e-6)] = 0
    mask = np.interp(np.arange(120), [0, 20, 99, 119], [0, 1, 1, 0])
    def render(table):
        dense = cv2.resize(table.astype('f'), (120, 120), interpolation=cv2.INTER_LINEAR)
        delta = np.zeros((192, 192), dtype='f')
        delta[AREA] = (dense*design).sum(-1)*np.outer(mask, mask)
        return delta
    return render(mean), np.stack([render(field) for field in response])
