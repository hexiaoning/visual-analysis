"""Learn coupled contour and shading changes in aligned four-frame exposures."""
import cv2
import numpy as np

# Left and right orbital regions, nose and lips. Coordinates are crop-relative.
REGIONS = ((191, 233, 49, 25), (321, 233, 49, 25),
           (256, 309, 44, 31), (256, 372, 62, 29))
ROI = np.s_[144:456, 72:440]


def gray(image):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected 512px BGR8 portrait")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[ROI].astype('f')


def design(observation):
    """Construct local shape derivatives and occlusion contrast channels."""
    x = gray(observation)
    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)
    smooth = blur(x, 2.)
    mid = blur(x, 7.)
    low = blur(x, 16.)
    shadow = np.maximum(low-smooth, 0)
    gy, gx = np.gradient(smooth)
    light = np.sqrt(blur((x-low)**2, 8.) + 4.)
    yy, xx = np.indices(x.shape, dtype='f')
    rows = []
    for cx, cy, w, h in REGIONS:
        u, v = (xx+72-cx)/w, (yy+144-cy)/h
        attention = np.exp(-.5*u*u-1.5*v*v)
        # Center vertical expansion near the observed dark line.
        shift = np.sum(attention*shadow*v)/max(1., np.sum(attention*shadow))
        v = v - np.clip(shift, -.5, .5)
        gate = np.exp(-.5*(u*u+v*v))
        for layer in (gx*3, gy*3, gy*v*6, gy*u*4, gx*u*4,
                      x-smooth, smooth-mid, mid-low, shadow, shadow*v, light, light*u):
            rows.append(gate*layer)
    return np.stack(rows, axis=-1)


def encode(observation, frames, support):
    if len(frames) != 4 or support.shape != (512, 512) or not np.any(support[ROI]):
        raise ValueError("Four frames and measured observations required")
    take = support[ROI][::2, ::2].astype(bool)
    d = design(observation)[::2, ::2][take].astype('d')
    y = np.stack([gray(f)[::2, ::2][take] for f in frames], axis=1)
    y -= y.mean(axis=1, keepdims=True)
    g = d.T @ d
    ridge = .015*np.trace(g)/len(g) + 1.
    return np.linalg.solve(g+ridge*np.eye(len(g)), d.T @ y).T


def learn(groups):
    """Return equal video weighted scatter; no privileged time direction."""
    if not groups:
        raise ValueError("No training data")
    cov = []
    for samples in groups:
        if (samples.ndim != 3 or samples.shape[1:] != (4, 48) or not len(samples)
                or not np.isfinite(samples).all()):
            raise ValueError("Incomplete or invalid coefficient sequence")
        centered = (samples-samples.mean(1, keepdims=True)).reshape(-1, 48)
        cov.append((centered.T @ centered)/len(centered))
    return np.mean(cov, axis=0)


def variations(image, covariance, count=4):
    """Find the dominant predicted changes on this input under learned scatter."""
    if (covariance.shape != (48, 48) or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T) or not 1 <= count <= 48):
        raise ValueError("Expected symmetric coefficient scatter")
    eig, axes = np.linalg.eigh(covariance)
    if eig.min() < -1.e-6:
        raise ValueError("Negative variance")
    root = axes*np.sqrt(np.maximum(eig, 0))
    d = design(image)
    coarse = d[::3, ::3].reshape(-1, 48) @ root
    _, directions = np.linalg.eigh(coarse.T @ coarse)
    changes = d @ (root @ directions[:, :-count-1:-1]).astype('f')
    return changes.transpose(2, 0, 1)


def pair(image, variation, amount):
    gray(image)
    if (variation.shape != (312, 368) or not np.isfinite(variation).all()
            or not np.isfinite(amount) or amount < 0):
        raise ValueError("Invalid variation")
    pixels = image[ROI].astype(np.int16)
    cap = np.minimum(pixels, 255-pixels)
    step = np.rint(42*np.tanh(amount*variation/42)).astype(np.int16)
    delta = np.clip(step[..., None], -cap, cap)
    out = [image.copy(), image.copy()]
    out[0][ROI] = pixels+delta
    out[1][ROI] = pixels-delta
    return out
