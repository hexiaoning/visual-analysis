"""Learn local WFLW shape uncertainty from disjoint exposure sequences."""
import cv2
import numpy as np

PARTS = (slice(33, 51), slice(51, 60), slice(60, 76), slice(76, 96))
MODES = np.array([[1, 1, 1, 1], [-1, -1, 1, -1],
                  [1, -1, -1, 1], [-1, 1, -1, -1]], dtype='f')


def normalized(points):
    p = np.asarray(points, dtype='f')
    if p.shape[-2:] != (98, 2) or not np.isfinite(p).all():
        raise ValueError("Expected finite WFLW geometry")
    a = p[..., 60:68, :].mean(-2)
    b = p[..., 68:76, :].mean(-2)
    axis = b-a
    span = np.linalg.norm(axis, axis=-1)
    if np.any(span < 20):
        raise ValueError("Degenerate eye axis")
    t = axis/span[..., None]
    rotation = np.stack((t, np.stack((-t[..., 1], t[..., 0]), -1)), -1)
    scale = span[..., None, None]/136.
    return (p-(.5*(a+b))[..., None, :])@rotation/scale, rotation, scale


def train(pairs, videos):
    p, _, _ = normalized(pairs)
    if p.ndim != 4 or p.shape[1] != 5 or len(p) != len(videos):
        raise ValueError("Expected observations with four references")
    keys, index, counts = np.unique(videos, return_inverse=True, return_counts=True)
    if len(keys) < 2:
        raise ValueError("Independent training recordings required")
    delta = p[:, 1:]-p[:, :1]
    w = np.repeat(1./counts[index], 4)
    w /= w.sum()
    models = []
    for part in PARTS:
        d = delta[:, :, part].reshape(len(w), -1)
        # Suppress large pose/detection errors, keep local shape and some translation.
        d = d.reshape(len(w), -1, 2)
        d -= .7*d.mean(1, keepdims=True)
        d = np.clip(d, -12., 12.).reshape(len(w), -1)
        center = w@d
        c = d-center
        vals, vec = np.linalg.eigh((c*w[:, None]).T@c)
        axis = vec[:, -1]
        axis *= 1 if axis[np.argmax(abs(axis))] >= 0 else -1
        spread = 1.6*np.sqrt(max(0., vals[-1]))*axis
        models.append(np.stack([center, spread]).reshape(2, -1, 2).astype('f'))
    return models


def targets(observation, prior, models):
    p, rot, scale = normalized(observation)
    q, _, _ = normalized(prior)
    if p.ndim != 2 or q.ndim != 2 or len(models) != 4:
        raise ValueError("Expected single observation and four part models")
    results = np.repeat(np.asarray(observation, dtype='f')[None], 4, axis=0)
    for k, (part, model) in enumerate(zip(PARTS, models)):
        center, spread = model
        # Keep part placement from input, borrow only relative prior shape.
        residual = q[part]-p[part]
        residual -= residual.mean(0)
        d = .35*residual+center+MODES[:, k, None, None]*spread
        results[:, part] += (d@rot.T)*scale
    return results


def render(image, source, target):
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected an aligned BGR image")
    for pts in (source, target):
        normalized(pts)
    a, b = [np.asarray(t, dtype='f')[33:96] for t in (source, target)]
    delta = a-b
    delta *= np.minimum(1., 24./np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True)))

    def radial(d):
        return np.exp(-d/1152.)+.45*np.exp(-d/128.)

    k = radial(((b[:, None]-b[None])**2).sum(2))
    coeff = np.linalg.solve(k+.065*np.eye(len(k)), delta).astype('f')
    y, x = np.indices((128, 128), dtype='f')*4+1.5
    flow = radial((x[..., None]-b[:, 0])**2+(y[..., None]-b[:, 1])**2)@coeff
    flow = cv2.resize(flow, (512, 512), interpolation=cv2.INTER_CUBIC)
    slopes = [np.linalg.norm(np.diff(flow, axis=j), axis=2).max() for j in (0, 1)]
    flow *= min(1., .88/max(.01, np.hypot(*slopes)))
    y, x = np.indices((512, 512), dtype='f')
    return cv2.remap(image, np.stack((x, y), -1)+flow, None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT_101)


def joint_modes(pairs, videos):
    """Compress whole-face residuals to four modes with a fixed central option."""
    p, _, _ = normalized(pairs)
    if p.ndim != 4 or p.shape[1] != 5 or len(p) != len(videos):
        raise ValueError("Expected observations with four references")
    keys, index, counts = np.unique(videos, return_inverse=True, return_counts=True)
    if len(keys) < 2:
        raise ValueError("Independent training recordings required")
    w = np.repeat(1./counts[index], 4)
    w /= w.sum()
    d = (p[:, 1:, 33:96]-p[:, :1, 33:96]).reshape(len(w), 63, 2)
    # Exclude gross landmark failures and avoid large displacements.
    d *= np.minimum(1., 14./np.maximum(np.linalg.norm(d, axis=2, keepdims=True), .01))
    def distances(m):
        return np.linalg.norm(d-m, axis=2).mean(1)
    centers = [np.zeros_like(d[0])]
    best = distances(centers[0])
    # Greedy weighted reduction in nearest-mode error, keeping correlations.
    for _ in range(3):
        candidate = max((.75*q for q in d),
                        key=lambda q: float(w@np.maximum(best-distances(q), 0.)))
        centers.append(candidate)
        best = np.minimum(best, distances(candidate))
    return np.stack(centers)


def joint_targets(points, modes):
    p, rot, scale = normalized(points)
    if p.ndim != 2 or np.shape(modes) != (4, 63, 2) or not np.isfinite(modes).all():
        raise ValueError("Expected four whole-face residuals")
    q = np.repeat(np.array(points, dtype='f')[None], 4, 0)
    q[:, 33:96] += (modes@rot.T)*scale
    return q