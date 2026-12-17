"""Probe a blind restorer in several frames, then compensate its observed bias."""
import cv2
import numpy as np

import portrait_joint_heads as joint


# Vary scale, roll, handedness and sampling phase while leaving the camera fixed.
VIEWS = ((-7., 1.12, 5., -3., False), (7., 1.12, -5., 3., True),
         (-6., .91, -4., 5., True), (6., .91, 4., -5., False))


def _pixels(x):
    return np.uint8(np.clip(np.rint(x), 0., 255.))


def _guide(raw, replay, preview):
    """Split measured bias into local displacement and remaining color error."""
    if np.array_equal(raw, replay):
        return preview
    s = len(raw)
    y = cv2.cvtColor(np.float32(replay), cv2.COLOR_BGR2GRAY)
    residual = np.float32(raw)-replay
    gray = cv2.cvtColor(residual, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=.125)

    def smooth(a):
        return cv2.GaussianBlur(a, (0, 0), .85)

    # Local regularized two-variable least squares in observation pixels.
    a, b, c = smooth(gx*gx)+25., smooth(gx*gy), smooth(gy*gy)+25.
    d, e = smooth(gx*gray), smooth(gy*gray)
    det = a*c-b*b
    u, v = (c*d-b*e)/det, (a*e-b*d)/det
    scale = 1./np.sqrt(1.+(u*u+v*v)/.30**2)
    motion = np.stack([u*scale, v*scale], axis=-1)
    remainder = residual - (scale*(gx*u+gy*v))[..., None]

    def enlarge(x):
        return cv2.resize(x, (512, 512), interpolation=cv2.INTER_CUBIC)

    row, col = np.indices((512, 512), np.float32)
    grid = np.stack([col, row], axis=-1) + enlarge(motion)*(512./s)
    shifted = cv2.remap(preview, grid, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return _pixels(shifted + enlarge(18.*np.tanh(remainder/18.)))


def _restore(preview, center, restore, spec):
    angle, zoom, tx, ty, flip = spec
    transform = cv2.getRotationMatrix2D((255.5, 279.5), angle, zoom)
    transform[:, 2] += (tx, ty)
    if flip:
        transform[0] *= -1
        transform[0, 2] += 511.

    def warp(pic, matrix):
        return cv2.warpAffine(pic, matrix, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)

    image = restore(warp(preview, transform))
    if not isinstance(image, np.ndarray) or image.shape != center.shape or image.dtype != np.uint8:
        raise ValueError("Invalid restored image")
    aligned = warp(image, cv2.invertAffineTransform(transform))
    # Taper the outer part of each view to exclude extrapolated borders.
    y, x = np.indices((512, 512), np.float32)
    radius = np.hypot((x-256.)/179., (y-280.)/182.)
    mask = np.clip((1.095-radius)/.24, 0., 1.)[..., None]
    return _pixels(center + mask*(np.float32(aligned)-center))


def render(raw, center, predict, restore):
    """Yield the first and bias-corrected hypothesis for each frame."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("Expected an aligned center reproducing the observation")
    base = next(joint.candidates(raw, predict))
    preview = cv2.resize(base, (512, 512), interpolation=cv2.INTER_CUBIC)
    for spec in VIEWS:
        draft = preview
        for attempt in range(2):
            pic = _restore(draft, center, restore, spec)
            low = camera.forward(pic)
            error = float(np.mean((np.float32(low)-raw)**2)**.5)
            yield camera.project_smooth(raw, pic), error
            if attempt == 0:
                draft = _guide(raw, low, preview)
