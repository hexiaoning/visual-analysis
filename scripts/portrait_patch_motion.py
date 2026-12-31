"""Predict a four-state luma residual from local structure in one exposure."""
import cv2
import numpy as np


def patches(observed, forecast, rows, cols):
    """Gather multiscale image structure and temporal differences at 192px."""
    if observed.shape != (192, 192):
        raise ValueError("Expected 192px planes")
    return grid_patches(observed, forecast, rows, cols)


def grid_patches(observed, forecast, rows, cols):
    """Gather the same features without resizing a native-resolution frame."""
    if (observed.ndim != 2 or min(observed.shape) < 7
            or forecast.shape != (4, *observed.shape)
            or not np.isfinite(observed).all() or not np.isfinite(forecast).all()
            or rows.shape != cols.shape or rows.ndim != 1
            or any(x.dtype.kind not in 'iu' or np.any((x < 0) | (x >= limit))
                   for x, limit in zip((rows, cols), observed.shape))):
        raise ValueError("Expected finite planes and valid pixel coordinates")
    x = observed.astype(np.float32)
    z = forecast.astype(np.float32)
    center = cv2.GaussianBlur(x, (0, 0), 3.)
    low = cv2.GaussianBlur(x, (0, 0), 1.)
    high = x-low
    scale = np.sqrt(9. + cv2.GaussianBlur((x-center)**2, (0, 0), 3.))[rows, cols]
    planes = [x-center, high*2., z.mean(0)-x, (z[0]-z[3])*.5,
              z[1]-z[2], (z[0]+z[3]-z[1]-z[2])*.5]
    features = []
    for step, group in ((1, planes), (3, planes[:1]+planes[2:4])):
        padded = np.pad(np.stack(group, 2), ((6, 6), (6, 6), (0, 0)), mode="reflect")
        yy, xx = rows.astype(int)+6, cols.astype(int)+6
        offsets = range(-2, 3) if step == 1 else range(-1, 2)
        for v in offsets:
            for u in offsets:
                if step == 3 and not (v or u):
                    continue
                features.append(padded[yy+v*step, xx+u*step])
    return np.clip(np.concatenate(features, 1)/scale[:, None], -6., 6.), scale


def orient_target(forecast, reference):
    """Resolve reversal once per training sequence, never per patch."""
    if forecast.shape != (4, 192, 192) or reference.shape != forecast.shape:
        raise ValueError("Expected two sets of four temporal planes")
    a, b = [p[:, 52:158, 40:152].astype(np.float32) for p in (forecast, reference)]
    return reference[::-1] if ((a-a[::-1])*(b-b[::-1])).sum() < 0 else reference


def forward(x, weights):
    w, b, u, c, v, d = weights
    first = np.maximum(x@w+b, 0.)
    second = np.maximum(first@u+c, 0.)
    return first, second, second@v+d


def correct(observed, forecast, weights):
    y, x = np.indices((192, 192))
    data, scale = patches(observed, forecast, y.ravel(), x.ravel())
    delta = forward(data, weights)[2]
    return forecast + (delta*scale[:, None]).T.reshape(4, 192, 192)


def edge_loss(prediction, target):
    """Loss, exact output gradient and RMS edge ratio on adjacent pixel pairs.

    Consecutive rows form a pair. Columns 0:4 hold target corrections and
    4:8 the base luma sequence, both divided by the common pair scale.
    Column 8 maps predicted local units to that common scale.
    """
    if (prediction.ndim != 2 or prediction.shape[1] != 4 or not len(prediction)
            or len(prediction) % 2 or target.shape != (len(prediction), 9)
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()
            or (target[:, 8] <= 0).any()):
        raise ValueError("Expected adjacent four-state samples and positive scale ratios")

    def diff(z):
        return z[::2]-z[1::2]

    def rms(z):
        return np.sqrt(np.mean(z*z)+1.e-5)

    ratio = target[:, 8:]
    residual = prediction*ratio-target[:, :4]
    actual = diff(prediction*ratio+target[:, 4:8])
    desired = diff(target[:, :4]+target[:, 4:8])
    a, b = rms(actual), rms(desired)
    cost = (.2*np.mean(residual**2)+np.mean((actual-desired)**2)
            + 1.5*(a-b)**2)
    gradient = (actual-desired)+1.5*(a-b)/a*actual
    updates = .2*residual
    updates[::2] += 2*gradient
    updates[1::2] -= 2*gradient
    return float(cost), updates*ratio/(2*len(prediction)), float(a/b)
