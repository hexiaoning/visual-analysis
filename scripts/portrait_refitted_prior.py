"""Train local portrait corrections on independent sharp images reblurred by an estimated PSF."""
import cv2
import numpy as np
from scipy import fft
from portrait_ordered_inverse import _bands


def field_from_controls(controls, shape):
    points = np.asarray(controls, dtype=np.float32)
    if points.shape != (4, 4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected a finite 4 by 4 field of xy displacements")
    h, w = shape
    return cv2.resize(points, (w, h), interpolation=cv2.INTER_CUBIC)


def _weak_direction(src, k, motion, detail):
    h, w = src.shape[:2]
    y, x = np.indices((h, w), dtype=np.float32)
    shifted = cv2.remap(src, x+motion[..., 0], y+motion[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101)
    delta = shifted - src + float(detail) * (src-cv2.GaussianBlur(src, (0, 0), 1.1))
    pad = max(16, max(k.shape) // 2)
    wide = np.pad(delta, ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    nh, nw = wide.shape[:2]
    power = np.abs(fft.rfft2(k, s=(nh, nw)))**2
    lap = 4 - 2*np.cos(2*np.pi*fft.fftfreq(nh)[:, None]) - 2*np.cos(2*np.pi*fft.rfftfreq(nw))
    ridge = .010 + .0007 * lap
    weak = (ridge / (power + ridge)).astype(np.float32)
    perturb = fft.irfft2(fft.rfft2(wide, axes=(0, 1))*weak[..., None],
                         s=(nh, nw), axes=(0, 1))[pad:-pad, pad:-pad]
    return perturb


def simulated_pair(image, kernel, rng, *, with_motion=False):
    """Generate one perturbed exposure pair without using a matching test reference."""
    src = np.asarray(image, dtype=np.float32)
    k = np.asarray(kernel, dtype=np.float64)
    if (src.ndim != 3 or src.shape[-1] != 3 or min(src.shape[:2]) < 2
            or not np.isfinite(src).all() or src.min() < 0 or src.max() > 255
            or k.ndim != 2 or any(n % 2 == 0 for n in k.shape) or k.min() < 0
            or not np.isfinite(k).all() or k.sum() <= 0):
        raise ValueError("Expected a finite RGB image and positive odd-sized PSF")
    k = k / k.sum()
    motion = field_from_controls(rng.uniform(-1.8, 1.8, (4, 4, 2)), src.shape[:2])
    detail = float(rng.uniform(.18, .72))
    perturb = _weak_direction(src, k, motion, detail)
    blur = cv2.filter2D(src, -1, k)
    for amount in (2.5, 1.85, 1.35, 1., .7, .48, .32, .2, .12, .06, .02, 0.):
        other = np.rint(np.clip(src + amount*perturb, 0., 255.))
        second = cv2.filter2D(other, -1, k)
        recorded = np.rint(.5*(blur+second)).clip(0., 255.)
        if all(np.max(np.abs(diff)) <= .018*255 and np.mean(diff**2) <= (.0055*255)**2
               for diff in (blur-recorded, second-recorded)):
            pair = recorded.astype(np.uint8), other.astype(np.uint8), amount
            if with_motion:
                return (*pair, motion, detail)
            return pair
    raise ArithmeticError("No admissible synthetic pair")


def _directional_features(center, bands, kernel, motion, detail, amount, rows, cols, strength):
    """Evaluate signed weak responses of different inverse bands for a proposed motion."""
    k = np.asarray(kernel, dtype=np.float64)
    k = k / k.sum()
    motion = np.asarray(motion, dtype=np.float32)
    if (motion.shape != center.shape[:2]+(2,) or not np.isfinite(motion).all()
            or not np.isfinite([detail, amount]).all() or amount < 0):
        raise ValueError("Invalid motion or exposure factors")
    strength = np.asarray(strength, dtype=np.float32)
    if (strength.shape != (len(rows), 1) or np.any(strength <= 0)
            or not np.isfinite(strength).all()):
        raise ValueError("Invalid response scale")
    flow = motion[rows, cols]
    factors = np.array([detail, amount, amount * detail], dtype=np.float32)
    features = [flow, np.abs(flow), np.broadcast_to(factors, (len(flow), 3))]
    for image in (center, bands[3], bands[5]):
        response = _weak_direction(image, k, motion, detail)
        signal = response[rows, cols]/strength
        smooth = cv2.GaussianBlur(response, (0, 0), .65)[rows, cols]/strength
        features.extend((signal, signal*amount, smooth*amount))
    return np.concatenate(features, axis=1).clip(-8., 8.).astype(np.float32)


def local_features(raw, kernel, rows, cols, *, hypothesis=None):
    """Compute brightness-normalized neighborhoods of multiple inverse bands."""
    center, bands = _bands(raw, kernel)
    h, w = center.shape[:2]
    rows, cols = np.asarray(rows), np.asarray(cols)
    if (rows.ndim != 1 or rows.shape != cols.shape or not len(rows)
            or rows.dtype.kind not in 'iu' or cols.dtype.kind not in 'iu'
            or rows.min() < 0 or rows.max() >= h or cols.min() < 0 or cols.max() >= w):
        raise ValueError("Expected paired pixel coordinates in the image")
    gray = center.mean(axis=2)
    low = cv2.GaussianBlur(gray, (0, 0), 1.3)
    scale = np.sqrt(9.+cv2.GaussianBlur((gray-low)**2, (0, 0), 2.6))
    strength = scale[rows, cols, None]
    selected = center[rows, cols]
    ys, xs = rows.astype(np.intp), cols.astype(np.intp)
    def patches(a, r):
        wide = np.pad(a, ((r, r), (r, r)), mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(wide, (2*r+1, 2*r+1))
        return windows[ys, xs].reshape(len(rows), -1)
    features = [(patches(gray, 3)-gray[rows, cols, None])/strength]
    for i in (0, 1, 3, 5):
        band = bands[i]
        features.append(patches(band.mean(axis=2), 2)/strength)
        features.append(band[rows, cols]/strength)
    features.extend((selected/128.-1., np.log(strength)-2.))
    if hypothesis is not None:
        motion, detail, amount = hypothesis
        features.append(_directional_features(center, bands, kernel, motion, detail, amount,
                                              rows, cols, strength))
    return selected, strength, np.concatenate(features, axis=1).clip(-8., 8.).astype(np.float32)


def predict_pair(raw, kernel, weights, *, hypothesis=None):
    """Evaluate a local network using NumPy. Camera replay is still required."""
    y, x = np.indices(raw.shape[:2])
    base, scale, hidden = local_features(raw, kernel, y.ravel(), x.ravel(), hypothesis=hypothesis)
    if not weights:
        raise ValueError("Missing local network")
    for i, (matrix, bias) in enumerate(weights):
        matrix, bias = np.asarray(matrix), np.asarray(bias)
        if (matrix.ndim != 2 or matrix.shape[0] != hidden.shape[1] or bias.shape != (matrix.shape[1],)
                or not np.isfinite(matrix).all() or not np.isfinite(bias).all()):
            raise ValueError("Invalid local network")
        hidden = hidden @ matrix + bias
        if i+1 < len(weights):
            hidden = np.maximum(hidden, hidden * .15)
    if hidden.shape[1] != 6:
        raise ValueError("Expected two RGB corrections per location")
    result = base[:, None, :] + scale[:, None, :] * hidden.reshape(len(base), 2, 3)
    return result.transpose(1, 0, 2).reshape(2, *raw.shape).clip(0., 255.)


def hypotheses(digest, shape):
    """Eight constant directions and four input-seeded, spatially varying fields."""
    if not isinstance(digest, bytes) or len(digest) != 32:
        raise ValueError("Expected the 32-byte digest of the input")
    rng = np.random.default_rng(int.from_bytes(digest[:6], 'big'))
    for i in range(12):
        if i < 8:
            angle = i*np.pi/4.
            direction = np.array([np.cos(angle), np.sin(angle)]) * 1.32
            controls = np.broadcast_to(direction, (4, 4, 2))
        else:
            controls = rng.uniform(-1.8, 1.8, (4, 4, 2))
        yield field_from_controls(controls, shape), .43, 1.65
