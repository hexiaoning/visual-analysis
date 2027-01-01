"""A local linear readout for midpoint luminance from temporal coefficient maps."""
import numpy as np
import cv2


def channels(y, coefficients):
    if (y.ndim != 2 or coefficients.shape != (4, *y.shape) or
            not np.isfinite(y).all() or not np.isfinite(coefficients).all()):
        raise ValueError("Expected luminance and four finite temporal maps")
    # Only even terms survive reversal of the timeline.
    return np.stack([y-cv2.GaussianBlur(y, (0, 0), 3.), coefficients[1], coefficients[3]])


def moments(y, coefficients, target):
    if target.shape != y.shape or min(y.shape) < 64:
        raise ValueError("Need a corresponding midpoint target")
    x = channels(y, coefficients)
    z = np.lib.stride_tricks.sliding_window_view(x, (5, 5), axis=(1, 2))
    patches = z[:, 22:-22:3, 22:-22:3].transpose(1, 2, 0, 3, 4).reshape(-1, 75)
    t = (target-y)[24:-24:3, 24:-24:3].reshape(-1)
    a = np.column_stack([patches, t]).astype('d')
    return a.T@a/len(a)


def fit(gram):
    if gram.shape != (76, 76) or not np.isfinite(gram).all():
        raise ValueError("Expected pooled training moments")
    x = gram[:75, :75]
    ridge = .0001*np.trace(x)+.0001
    return np.linalg.solve(x+ridge*np.eye(75), gram[:75, 75]).reshape(3, 5, 5)


def correct(y, coefficients, filters):
    return sum(cv2.filter2D(x, cv2.CV_32F, k) for x, k in zip(
        channels(y, coefficients), filters, strict=True)).clip(-48., 48.)
