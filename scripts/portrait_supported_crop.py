"""Prepare aligned single-image crops without reflecting faces outside the source."""
import cv2
import numpy as np


def supported_crop(frame, affine):
    """Keep measured pixels intact and diffuse edge colours outside the frame."""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Expected a non-empty BGR image")
    matrix = np.asarray(affine, dtype=np.float64)
    if (matrix.shape != (2, 3) or not np.isfinite(matrix).all() or
            abs(np.linalg.det(matrix[:, :2])) < 1e-9):
        raise ValueError("Expected an invertible 2x3 affine transform")
    size = (512, 512)
    valid = cv2.warpAffine(np.ones(frame.shape[:2], np.float32), matrix, size)
    if not np.any(valid == 1):
        raise ValueError("No measured pixels in crop")
    extended = cv2.warpAffine(frame, matrix, size, borderMode=cv2.BORDER_REPLICATE)
    outside = (valid < 1).astype(np.uint8)
    if not outside.any():
        return extended, valid
    # Increasing blur with distance avoids replicating long high-contrast streaks.
    distance = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    result = extended.astype(np.float32)
    for previous, radius in [(0, 4), (4, 16), (16, 48)]:
        weight = np.clip((distance-previous)/(radius-previous), 0., 1.)
        smooth = cv2.GaussianBlur(extended.astype(np.float32), (0, 0), radius*.5)
        result += (smooth-result)*weight[..., None]
    return np.rint(result).astype(np.uint8), valid


def directional_detail(pic):
    """Experimental edge correction limited to the local colour range."""
    if (not isinstance(pic, np.ndarray) or pic.dtype != np.uint8 or
            pic.shape != (512, 512, 3)):
        raise ValueError("Expected a 512x512 BGR crop")
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def blur(z, sigma):
        return cv2.GaussianBlur(z, (0, 0), sigma)

    def gradient(z):
        return [cv2.Sobel(z, -1, i, 1-i, scale=.125) for i in (0, 1)]

    a = blur(y, .85)
    gx, gy = gradient(a)
    xx, xy, yy = [blur(z, 2.3) for z in (gx*gx, gx*gy, gy*gy)]
    # Structure tensor coherence suppresses corrections on isotropic texture.
    strength = np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+4)
    inv = 1/np.sqrt(1+gx*gx+gy*gy)
    dx, dy = gx*inv, gy*inv
    ux, uy = gradient(gx)
    _, vy = gradient(gy)
    bend = dx*dx*ux+2*dx*dy*uy+dy*dy*vy
    step = -np.tanh(bend/1.4)*np.minimum(11., .85/inv)
    change = np.rint(strength*(step+.4*(a-blur(y, 2.1)))).astype(np.int32)
    kernel = np.ones((5, 5), np.uint8)
    return np.clip(pic.astype(np.int32)+change[..., None],
                   cv2.erode(pic, kernel), cv2.dilate(pic, kernel)).astype(np.uint8)
