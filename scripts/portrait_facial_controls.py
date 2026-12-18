"""Single-frame counterfactual expressions using training-only latent regressions."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import locate, frame


def regression(observations):
    """Return four rows of ridge weights for streaming W+ and spatial maps."""
    data = np.asarray(observations, float)
    if (data.ndim != 2 or data.shape[1] != 12 or len(data) < 48
            or not np.isfinite(data).all() or np.any(data.std(0) < 1.e-5)):
        raise ValueError("Expected nonconstant measurements on 48 or more photos")
    norm = (data - data.mean(0)) / data.std(0)
    z = np.clip(norm, -2.5, 2.5)
    z -= z.mean(0)
    weights = np.linalg.solve(z.T @ z + .18*len(z)*np.eye(z.shape[1]), z.T)
    # Lids, horizontal gaze, mouth aperture and visible tooth brightness.
    return np.float32(weights[[0, 6, 4, 8]])


# Coefficients describe standardized training measurements, not probabilities.
COMMANDS = ((3.05, 0., 1.4, 1.65), (-3.05, 0., -1.4, -1.5),
            (0., 4.25, 1.75, -1.6), (0., -4.25, -.7, 2.25))


def steer(features, directions, control):
    """Keep fine modulation conditioned on this input at 128, 256 and 512."""
    weights = np.asarray(control, np.float32)
    if (weights.shape != (4,) or not np.isfinite(weights).all() or len(features) != 15
            or len(directions) != 9 or np.max(abs(weights)) > 5):
        raise ValueError("Invalid controls or encoder outputs")
    edited = []
    for i, (original, basis) in enumerate(zip(features, directions)):
        if (original.shape[0] != 1 or basis.shape != (4, *original.shape[1:])
                or not np.isfinite(basis).all()):
            raise ValueError("Invalid basis")
        delta = (weights @ basis.reshape(4, -1)).reshape(original.shape)
        if i == 0:
            delta[:, :2] = 0
            delta[:, 2:5] *= .4
            delta[:, 11:] *= .65
        else:
            delta *= (.35, .6, .8, .85)[(i-1)//2]
        edited.append(original+delta)
    return tuple(edited)+tuple(features[9:])


def masks(points):
    """Separate eye and mouth changes at an integer camera row between features."""
    centers, along, down, scale = frame(points)
    lips = np.asarray(points)[76:88].mean(0)
    eye_y = centers[:, 1].max()
    if lips[1]-eye_y < 72.:
        raise ValueError("Eye and mouth regions not separated")
    seam = 16 * round((eye_y+lips[1])/32.)
    y, x = np.indices((512, 512), dtype='f')

    def patch(center, width, height):
        dx, dy = (x-center[0])/scale, (y-center[1])/scale
        dist = np.hypot((along[0]*dx+along[1]*dy)/width, (down[0]*dx+down[1]*dy)/height)
        t = np.clip((1.17-dist)/.53, 0., 1.)
        return t*t*(3-2*t)
    eyes = np.maximum(*(patch(c, 61., 43.) for c in centers))
    mouth = patch(lips, 97., 56.)
    eyes *= np.clip((seam-4-y)/16, 0., 1.)
    mouth *= np.clip((y-seam-4)/16, 0., 1.)
    return np.float32(eyes), np.float32(mouth), seam


def proposals(raw, guide, encode, decode, infer, directions, commands=COMMANDS):
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.shape != (32, 32, 3):
        raise ValueError("Expected a 32px BGR8 observation")
    camera = BlockMeanCamera(16)
    features = encode(guide)

    def render(data):
        p = decode(data)
        if not isinstance(p, np.ndarray) or p.shape != (512, 512, 3) or p.dtype != np.uint8:
            raise ValueError("Invalid decoder output")
        return p.copy()

    def project(draft):
        pred = camera.forward(draft)
        error = (pred.astype('f')-raw)**2
        pic = camera.project_smooth(raw, draft)
        if not camera.contains(raw, pic):
            raise ArithmeticError("Failed exact replay")
        return pic, error
    base = render(features)
    image, error = project(base)
    try:
        eye, mouth, seam = masks(locate(image, infer))
    except ValueError:
        return [(image, error)], 288
    support = (eye+mouth)[:, :, None]
    rows = [(image, error)]
    for command in commands:
        proposal = render(steer(features, directions, command))
        draft = base + (proposal.astype('f')-base)*support
        rows.append(project(np.clip(np.rint(draft), 0, 255).astype('u1')))
    return rows, seam


def combine(rows, seam):
    """Cross two row bands. Whole camera blocks stay with their original parent."""
    if not rows or seam % 16 or not 16 <= seam < 512:
        raise ValueError("Expected a camera-aligned seam and at least one source")
    for image, error in rows:
        if (image.shape != (512, 512, 3) or image.dtype != np.uint8 or
                error.shape != (32, 32, 3) or not np.isfinite(error).all() or error.min() < 0):
            raise ValueError("Invalid source")
    for i, (top, a) in enumerate(rows):
        for j, (bottom, b) in enumerate(rows):
            pic = np.concatenate((top[:seam], bottom[seam:]))
            cost = np.sqrt((a[:seam//16].sum(dtype=float)+b[seam//16:].sum(dtype=float))/a.size)
            yield (i, j), pic, float(cost)


def balanced(labels, allowed, visible, dist, costs, budget):
    """Cover both control axes under the same pairwise appearance constraints."""
    from itertools import combinations

    n = len(labels)
    a = sorted(set(allowed))
    if (not a or n > 25 or a[0] < 0 or a[-1] >= n or not 1 <= budget <= 5
            or visible.shape != (n, n) or dist.shape != (n, n) or len(costs) != n
            or not np.isfinite(visible).all() or not np.isfinite(dist).all()
            or not np.isfinite(costs).all() or not np.allclose(visible, visible.T)):
        raise ValueError("Invalid compatibility problem")
    best = None
    for k in range(1, min(budget, len(a))+1):
        groups = np.array(list(combinations(a, k)), dtype=np.int32)
        ii, jj = np.triu_indices(k, 1)
        groups = groups[(visible[groups[:, ii], groups[:, jj]] >= 1.).all(axis=1)]
        if not len(groups):
            break
        axes = np.sort(np.asarray(labels)[groups], axis=1)
        unique = 1+(np.diff(axes, axis=1) != 0).sum(axis=1)
        count = unique.min(axis=1)*8 + unique.sum(axis=1)
        groups = groups[count == count.max()]
        for j in range(0, len(groups), 512):
            batch = groups[j:j+512]
            residual = dist[batch].min(axis=1)[:, a]
            losses = residual.mean(1)+.35*residual.max(1)
            costs_mean = np.asarray(costs)[batch].mean(1)
            winner = np.lexsort((costs_mean, losses))[0]
            key = (-int(count.max()), float(losses[winner]), float(costs_mean[winner]),
                   tuple(map(int, batch[winner])))
            if best is None or key < best:
                best = key
    return list(best[-1])


def select(variants, infer, budget=5, *, balance=False):
    """Cover both eyes and mouth without using test references or labels."""
    from portrait_texture_alignment import descriptors

    if not variants or not 1 <= budget <= 25:
        raise ValueError("Invalid candidate set or budget")
    shapes, bands, levels, costs = [], [], [], []
    for label, image, cost in variants:
        if not np.isfinite(cost) or cost < 0:
            raise ValueError("Invalid reprojection cost")
        points = locate(image, infer)
        centers, u, v, scale = frame(points)
        height = np.mean([(points[i+5:i+8]-points[i+1:i+4]) @ v for i in (60, 68)])
        gaze = np.mean((points[96:]-centers) @ u)
        mouth = (points[93:96]-points[89:92]) @ v
        shapes.append(np.array([height, gaze, mouth.mean()])/scale)
        desc = descriptors(image)[4].reshape(4, -1)
        bands.append(desc[[0, 1, 3]])
        levels.append(float(desc.std()))
        costs.append(cost)
    shapes, bands = np.array(shapes), np.array(bands)
    allowed = [i for i in range(len(variants)) if i == 0 or (
        costs[i] <= max(1.3*costs[0], costs[0]+.5) and
        .78*levels[0] <= levels[i] <= 1.28*levels[0])]
    # Require a shape change and high-band differences in the same region.
    motion = abs(shapes[:, None]-shapes[None, :]) / [2.6, 2.75, 5.]
    fine = np.sqrt(np.mean((bands[:, None]-bands[None, :])**2, axis=-1))
    detail = np.stack((fine[:, :, :2].min(2), fine[:, :, 2]), -1)/.012
    size = np.stack((motion[:, :, :2].max(2), motion[:, :, 2]), -1)
    visible = np.minimum(size, detail).max(2)
    dist = np.linalg.norm(np.minimum(size, 3.)+.25*np.minimum(detail, 3.), axis=-1)
    ids = [0]
    while len(ids) < budget:
        options = [i for i in allowed if visible[i, ids].min() >= 1.]
        if not options:
            break
        def loss(i):
            residual = dist[ids+[i]][:, allowed].min(0)
            return float(residual.mean()+.35*residual.max()), costs[i], i
        ids.append(min(options, key=loss))
    if balance:
        ids = balanced([v[0] for v in variants], allowed, visible, dist, costs, budget)
    return ids, dict(allowed=allowed, shapes=shapes.tolist(), levels=levels,
                     min_change=[float(visible[i, ids[:j]].min()) for j, i in enumerate(ids) if j])


def predict(raw, detail, encode, decode, infer, directions, budget=5, *, balance=False):
    """Only raw varies by subject. Return selected images with uncalibrated measurements."""
    from portrait_detail_branches import restore

    guide = restore(raw, detail)
    rows, seam = proposals(raw, guide, encode, decode, infer, directions)
    variants = list(combine(rows, seam))
    try:
        ids, info = select(variants, infer, budget, balance=balance)
    except ValueError:
        if len(variants) != 1 or not 1 <= budget <= 25:
            raise
        ids, info = [0], dict(levels=[None])
    return [(variants[i], info['levels'][i]) for i in ids]
