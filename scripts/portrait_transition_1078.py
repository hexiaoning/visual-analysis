"""Contrast-limited directional shock evolution for motion endpoints."""
import cv2
import numpy as np


def transitions(pic, support):
    """Narrow transitions without sharpening isolated speckles or padding."""
    if (pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or
            support.shape != pic.shape[:2] or not np.isfinite(support).all()):
        raise ValueError("expected a supported 512px BGR crop")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    mask = cv2.erode((support >= .999).astype('f'), np.ones((17, 17), 'uint8'))
    v, u = np.indices(y.shape, dtype='f')

    def smooth(z, s):
        return cv2.GaussianBlur(z, (0, 0), s)

    def grad(z):
        return [cv2.Sobel(z, -1, j, 1-j, scale=.125) for j in (1, 0)]

    dx, dy = grad(smooth(y, 1.5))
    power = smooth(dx*dx+dy*dy, 3.)
    coherence = np.hypot(smooth(dx*dx-dy*dy, 3.), 2*smooth(dx*dy, 3.))/(power+.35)
    strength = np.minimum(1., coherence*1.3)*mask
    x = y.copy()
    out = []
    for k in range(8):
        z = smooth(x, 1.3)
        a, b = grad(z)
        norm = np.sqrt(a*a+b*b+.1)
        nx, ny = a/norm, b/norm

        def along(frame, t):
            return cv2.remap(frame, u+t*nx, v+t*ny, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)

        # The sign of normal curvature switches at the transition midpoint.
        bend = 2*z-along(z, 2.)-along(z, -2.)
        direction = np.tanh(bend/(.25*norm+.25))
        left, right = along(x, -1.), along(x, 1.)
        # A convex update cannot create a new local extremum.
        target = np.where(direction > 0, np.maximum(left, right), np.minimum(left, right))
        x += .65*strength*abs(direction)*(target-x)
        x = np.clip(x, y-20., y+20.)
        if k in (2, 7):
            out.append(np.clip(np.rint(pic+(x-y)[..., None]), 0, 255).astype('uint8'))
    return np.stack(out)


def continuous(pic, support):
    """Single resampling using a smoothed, bounded normal displacement."""
    if (pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or
            support.shape != pic.shape[:2] or not np.isfinite(support).all()):
        raise ValueError("expected a supported 512px BGR crop")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    mask = cv2.erode((support >= .999).astype('f'), np.ones((19, 19), 'uint8'))
    v, u = np.indices(y.shape, dtype='f')
    z = cv2.GaussianBlur(y, (0, 0), 2.)
    dx, dy = [cv2.Sobel(z, -1, j, 1-j, scale=.125) for j in (1, 0)]
    norm = np.sqrt(dx*dx+dy*dy+.35)
    nx, ny = dx/norm, dy/norm
    def sample(sign):
        return cv2.remap(z, u+sign*nx, v+sign*ny, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    sign = np.tanh((2*z-sample(4.)-sample(-4.))/(norm+.5))
    flow = np.stack([nx*sign, ny*sign], axis=-1)
    flow = cv2.GaussianBlur(flow, (0, 0), 2.)*mask[..., None]
    out = []
    for amount in (1.5, 3.):
        moved = cv2.remap(pic, u+amount*flow[..., 0], v+amount*flow[..., 1],
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out.append(moved)
    return np.stack(out)