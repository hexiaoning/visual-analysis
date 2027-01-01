"""Fit motion inverses using only a scale pyramid of the current observation."""
import cv2
import numpy as np


def _shutter(axis, skew):
    # Deposit samples along an accelerating path, centered at its mean.
    u = np.linspace(-.5, .5, 31)
    position = u + skew*(u*u-np.mean(u*u))
    points = position[:, None]*np.asarray(axis)[None, :]+16
    k = np.zeros((33, 33), 'f')
    for x, y in points:
        i, j = int(x), int(y)
        k[j:j+2, i:i+2] += np.outer([1-y+j, y-j], [1-x+i, x-i])
    return k/k.sum()


def _offsets(axis):
    x, y = axis
    offsets = {(i, j) for i in range(-2, 3) for j in range(-2, 3)}
    for u in (-1., -.75, -.5, -.25, .25, .5, .75, 1.):
        for v in (-.1, 0., .1):
            offsets.add((round(x*u-y*v), round(x*v+y*u)))
    offsets.remove((0, 0))
    return sorted(offsets)


def _fit(levels, axis, skew, noise):
    offsets = _offsets(axis)
    kernel = _shutter(axis, skew)
    n = len(offsets)
    gram = np.zeros((n, n))
    cross = np.zeros(n)
    for z in levels:
        obs = cv2.filter2D(z, -1, kernel)
        # Sample an interior lattice to avoid fitting to reflected pixels.
        y, x = np.mgrid[24:z.shape[0]-24:2, 24:z.shape[1]-24:2].reshape(2, -1)
        base = obs[y, x]
        features = np.stack([obs[y+j, x+i]-base for i, j in offsets])
        gram += features @ features.T / len(x)
        cross += features @ (z[y, x]-base) / len(x)
    # With independent sensor noise, all differences share the center noise.
    variance = len(levels)*noise**2
    coef = np.linalg.solve(gram+variance*(np.eye(n)+1.), cross-variance)
    size = max(max(abs(a), abs(b)) for a, b in offsets)
    result = np.zeros((2*size+1, 2*size+1), 'f')
    for (i, j), c in zip(offsets, coef):
        result[size+j, size+i] = c
    result[size, size] = -coef.sum()
    return result


def alternatives(image, *, noise=1.25):
    """One neutral, six short, six long and twelve skewed shutter estimates."""
    if (image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 256
            or image.dtype != np.uint8 or not np.isfinite(noise) or noise <= 0):
        raise ValueError("Expected BGR8 pixels and positive noise")
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f')
    levels = [cv2.resize(y, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
              for s in (.5, .375)]
    # Limit ringing using the local observed contrast.
    mean = cv2.blur(y, (17, 17))
    limit = np.minimum(42., .95*np.sqrt(np.maximum(cv2.blur(y*y, (17, 17))-mean*mean, 0.))+1.)
    corrections = []
    for length, skew in ((5., 0.), (14., 0.), (14., -.85), (14., .85)):
        for theta in np.arange(6)*np.pi/6:
            axis = length*np.array([np.cos(theta), np.sin(theta)])
            filt = _fit(levels, axis, skew, noise)
            corrections.append(cv2.filter2D(y, -1, filt).clip(-limit, limit))
    neutral = np.median(corrections[:6], axis=0)
    return np.stack([np.rint(image+delta[..., None]).clip(0, 255).astype(np.uint8)
                     for delta in [neutral, *corrections]])
