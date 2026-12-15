"""Single-frame motion deblurring experiment. Inputs are BGR, output is one hypothesis.

The two rasters used to pick the gain come from the same exposure. Never
provide a second photograph, reference embedding or target to this policy.
"""
import cv2
import numpy as np


def _image(x, size):
    if not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.shape != (size, size, 3):
        raise ValueError(f"Expected {size}x{size} uint8 BGR image")


def _affine(matrix):
    matrix = np.asarray(matrix, np.float64)
    if (matrix.shape != (2, 3) or not np.isfinite(matrix).all()
            or abs(np.linalg.det(matrix[:, :2])) < 1e-9):
        raise ValueError("Invalid face alignment")
    return matrix


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def _profile(x):
    # Measure the central face, excluding padding and most background edges.
    y = cv2.cvtColor(x[160:430, 107:405].astype(np.float32), cv2.COLOR_BGR2GRAY)
    texture = float((y - _blur(y, 1.)).std())
    return texture, [float((_blur(y, a) - _blur(y, b)).std())
            for a, b in ((.65, 2.2), (1.4, 4.), (5., 11.))]


def refine(raw, scene):
    """On abstention return the input and accepted=False. Never display it as a result."""
    _image(raw, 512)
    _image(scene, 512)
    raw_texture, (_, observed, coarse) = _profile(raw)
    texture, (fine, restored, broad) = _profile(scene)
    if min(observed, restored, fine, coarse) < .1:
        return raw.copy(), dict(accepted=False, gain=0., reason="insufficient-contrast")
    # The input can already be full of fine screen texture. If deblurring
    # failed to lift this band, pass control back to the other generators.
    if texture <= 1.05 * raw_texture:
        return raw.copy(), dict(accepted=False, gain=0., reason="no-fine-gain")
    lift = restored / observed
    rolloff = broad / fine
    # Empirical development rule. Compensate less if deblurring already
    # increased medium-scale contrast or left a strong high-frequency signal.
    if rolloff >= 3. and broad < 1.6 * coarse:
        return scene.copy(), dict(accepted=True, gain=0., reason="limited-coarse-change")
    requested = 3. / max(1., lift) if rolloff >= 3. else .3
    gain = min((.3, .65, 1., 1.4, 1.95), key=lambda value: abs(value - requested))
    y = cv2.cvtColor(scene.astype(np.float32), cv2.COLOR_BGR2GRAY)
    change = _blur(y, .75) - _blur(y, 8.)
    out = np.clip(scene + gain * change[..., None], 0., 255.)
    return np.rint(out).astype(np.uint8), dict(accepted=True, gain=gain, lift=lift, rolloff=rolloff)


def context(original, matrix):
    """Use a crop of the original frame to avoid upsampling before deblurring."""
    if (not isinstance(original, np.ndarray) or original.dtype != np.uint8 or original.ndim != 3
            or original.shape[2] != 3 or min(original.shape[:2]) < 1):
        raise ValueError("Expected a nonempty BGR frame")
    matrix = _affine(matrix)
    center = cv2.invertAffineTransform(matrix) @ np.array([256., 266., 1.])
    h, w = original.shape[:2]
    if not (0 <= center[0] < w and 0 <= center[1] < h):
        raise ValueError("Face center outside the input frame")
    side = max(256, min(736, round(500 / np.linalg.norm(matrix[0, :2]))))
    x, y = (round(v) - side // 2 for v in center)
    left, top = max(0, -x), max(0, -y)
    padded = cv2.copyMakeBorder(original, top, max(0, y + side - h), left,
                                max(0, x + side - w), cv2.BORDER_REFLECT_101)
    region = padded[y + top:y + top + side, x + left:x + left + side]
    canvas = cv2.resize(region, (256, 256), interpolation=cv2.INTER_AREA)
    f = 256. / side
    forward = np.array([[f, 0., -x*f + (f-1)*.5], [0., f, -y*f + (f-1)*.5]], np.float32)
    transform = matrix @ np.vstack((cv2.invertAffineTransform(forward), (0., 0., 1.)))
    return canvas, transform


def merge(raw, canvas, transform, prediction):
    """Project a Concertormer Lite RGB NCHW residual into the aligned face."""
    _image(raw, 512)
    _image(canvas, 256)
    transform = _affine(transform)
    if (prediction.shape != (1, 3, 256, 256) or prediction.dtype != np.float32
            or not np.isfinite(prediction).all()):
        raise ValueError("Invalid motion prediction")
    y, x = np.mgrid[:256, :256].astype(np.float32)
    feather = np.clip(np.minimum.reduce((x, y, 255-x, 255-y))/17, 0, 1)
    scene = prediction[0, ::-1].transpose(1, 2, 0).clip(0, 1)
    residual = (scene - canvas.astype(np.float32)/255) * feather[..., None]
    change = cv2.warpAffine(residual, transform, (512, 512), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_CONSTANT)
    return np.clip((raw.astype(np.float32)/255 + change)*255 + .5, 0, 255).astype(np.uint8)


def estimate(original, matrix, infer, *, replicate_border=False):
    """Return a single estimate from a frame, its face transform and an offline model."""
    canvas, transform = context(original, matrix)
    border = cv2.BORDER_REPLICATE if replicate_border else cv2.BORDER_REFLECT_101
    raw = cv2.warpAffine(original, _affine(matrix), (512, 512), flags=cv2.INTER_LINEAR,
                         borderMode=border)
    blob = cv2.dnn.blobFromImage(canvas, 1./255, swapRB=True)
    scene = merge(raw, canvas, transform, infer(blob))
    return refine(raw, scene)
