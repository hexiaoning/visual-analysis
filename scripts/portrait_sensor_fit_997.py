"""Estimate multiple exposure states on the sensor grid, before face alignment."""
import cv2
import numpy as np

from portrait_camera_979 import pixels
from portrait_supported_crop import supported_crop

SIZE = 9
CLASSES = 12*3*3*2
D = SIZE*SIZE
TARGETS = 4


def classify(gray):
    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 32:
        raise ValueError("Expected a grayscale sensor image")
    y = gray.astype('f')
    low = cv2.GaussianBlur(y, (0, 0), 1.)
    dx, dy = (cv2.Sobel(low, -1, i, 1-i, scale=.125) for i in (1, 0))
    xx, yy, xy = [cv2.blur(q, (9, 9)) for q in (dx*dx, dy*dy, dx*dy)]
    orientation = np.arctan2(2*xy, xx-yy)
    angle = np.rint(orientation*6/np.pi).astype('i') % 12
    energy = xx+yy
    coherence = np.hypot(xx-yy, 2*xy)/(energy+.25)
    strength = (energy > 4).astype('i')+(energy > 36)
    anisotropy = (coherence > .4).astype('i')+(coherence > .8)
    noise = cv2.blur((y-low)**2, (9, 9))
    return ((angle*3+strength)*3+anisotropy)*2+(noise > .4*energy+1.)


def patches(gray):
    padded = cv2.copyMakeBorder(gray, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
    return np.lib.stride_tricks.sliding_window_view(padded, (SIZE, SIZE))


def training_targets(stack):
    """Remove dominant translation and order the remaining motion consistently."""
    if stack.ndim != 3 or len(stack) != 5 or stack.dtype != np.uint8 or min(stack.shape[1:]) < 96:
        raise ValueError("Expected an observation and four aligned sensor frames")
    images = stack.astype('f')
    a = images[0]
    h, w = a.shape
    def band(y):
        return cv2.GaussianBlur(y, (0, 0), 1.)-cv2.GaussianBlur(y, (0, 0), 5.)
    src = band(a)
    moves = []
    targets = []
    for b in images[1:]:
        scores = cv2.matchTemplate(band(b), src[24:-24, 24:-24], cv2.TM_CCOEFF_NORMED)
        iy, ix = np.unravel_index(scores.argmax(), scores.shape)
        dx, dy = int(ix)-24, int(iy)-24
        if max(abs(dx), abs(dy)) == 24 or scores.max() < .2:
            dx = dy = 0
        moves.append((dx, dy))
        registered = cv2.warpAffine(b, np.float32([[1, 0, -dx], [0, 1, -dy]]),
                                    (w, h), borderMode=cv2.BORDER_REFLECT_101)
        residual = registered-a
        targets.append(residual-cv2.GaussianBlur(residual, (0, 0), 4.))
    direction = np.subtract(moves[-1], moves[0])
    if direction[0]+.35*direction[1] < 0:
        targets.reverse()
    return np.stack(targets, -1)


def moments(stack, seed):
    target = training_targets(stack)
    image = stack[0]
    # Sample one point per 3x3 cell, varying phase between training examples.
    sl = np.s_[24+seed%3:-24:3, 24+seed//3%3:-24:3]
    c = classify(image)[sl].ravel()
    y = target[sl].reshape(-1, TARGETS)
    x = patches(image)[sl].reshape(-1, D).astype('f')
    x -= x[:, D//2:D//2+1].copy()
    samples = np.column_stack((x, y))
    out = np.zeros((CLASSES, D+TARGETS, D+TARGETS))
    for j in np.unique(c):
        z = samples[c == j].astype(float)
        out[j] = z.T@z
    return out


def fit(stats):
    if stats.shape != (CLASSES, D+TARGETS, D+TARGETS) or not np.isfinite(stats).all():
        raise ValueError("Invalid sensor moments")
    stats = stats+.015*stats.mean(0)
    gram = stats[:, :D, :D]
    cross = stats[:, :D, D:]
    reg = .012*np.trace(gram, axis1=1, axis2=2)/D+1.e-5
    kernel = np.linalg.solve(gram+reg[:, None, None]*np.eye(D), cross)
    variance = np.einsum('ijk,ijl,ilk->ik', kernel, gram, kernel)
    actual = np.diagonal(stats[:, D:, D:], axis1=1, axis2=2)
    gain = np.clip(np.sqrt(actual.clip(0)/(variance.clip(0)+1.e-5)), 1., 3.)
    return kernel.astype('f'), gain.astype('f')


def predict(image, model):
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected sensor BGR8 image")
    kernel, gain = model
    if kernel.shape != (CLASSES, D, TARGETS) or gain.shape != (CLASSES, TARGETS):
        raise ValueError("Invalid sensor model")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    labels = classify(y)
    x = patches(y)
    result = np.empty((*y.shape, TARGETS), 'f')
    idx = np.argsort(labels.ravel())
    bounds = np.searchsorted(labels.ravel()[idx], np.arange(CLASSES+1))
    for k in range(CLASSES):
        for start in range(bounds[k], bounds[k+1], 8192):
            row, col = np.divmod(idx[start:min(start+8192, bounds[k+1])], y.shape[1])
            z = x[row, col].reshape(-1, D).astype('f')
            z -= z[:, D//2:D//2+1].copy()
            result[row, col] = (z@kernel[k])*gain[k]
    return result.clip(-36., 36.)


def align_predictions(image, matrix, model):
    offsets = predict(image, model)
    return np.stack([supported_crop(pixels(image.astype('f')+d[..., None]), matrix)[0]
                     for d in np.moveaxis(offsets, -1, 0)])