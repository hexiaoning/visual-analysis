"""Conditional eye and mouth guides from pooled training features, never test references."""
import cv2
import numpy as np

import portrait_generator_shapes as generator
import portrait_joint_heads as joint
import portrait_shape_statistics as geometry


def _frames(points):
    eyes, u, v, scale = geometry.frame(points)
    mouth = .5*(points[90]+points[94])
    width = (points[82]-points[76])@u
    # Coordinates in the 128px guide use half-pixel sampling.
    for j, origin in enumerate([*eyes, mouth]):
        factor = np.clip(width/112., .76*scale, 1.25*scale) if j == 2 else scale
        basis = np.column_stack([u*factor, v*scale])
        shift = (origin+.5)/4.-.5-basis@np.array([23.5, 15.5])
        yield np.float32(np.column_stack([basis, shift]))


def _windows():
    y, x = np.indices((32, 48), np.float32)
    radius = [np.hypot((x-23.5)/w, (y-15.5)/h) for w, h in [(10., 5.7), (20., 9.5)]]
    for r in radius:
        w = np.clip((1.12-r)/.49, 0., 1.)
        yield w*w*(3.-2.*w)


def _bands(gray, points):
    fine = np.float32(gray)-cv2.GaussianBlur(np.float32(gray), (0, 0), 2.65)
    return np.stack([cv2.warpAffine(fine, matrix, (48, 32), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REFLECT_101) for matrix in _frames(points)])


def _rms(p, mask):
    return np.sqrt(np.sum(mask*p**2, axis=(-2, -1), keepdims=True)/mask.sum())


def _cluster(patches, mask, shape, count):
    scale = _rms(patches, mask)
    norm = patches/np.maximum(scale, 7.)
    features = (norm*mask).reshape(len(norm), -1)/np.sqrt(mask.sum()*norm.shape[1])
    # Conditioning on geometry prevents averaging open and closed eyes or lips together.
    x = np.column_stack((features, np.clip(shape, -2., 2.)*.44))
    d = np.sum(x*x, axis=1)
    seeds = [int(np.argmin(d))]
    gap = np.full(len(x), np.inf)
    while len(seeds) < count:
        gap = np.minimum(gap, np.sum((x-x[seeds[-1]])**2, axis=1))
        seeds.append(int(np.argmax(gap)))
    centers = x[seeds]
    for _ in range(16):
        loss = np.sum(centers*centers, axis=1)-2.*x@centers.T
        labels = loss.argmin(axis=1)
        centers = np.stack([x[labels == i].mean(0) for i in np.unique(labels)])
    # Omit sparse modes. The saved basis contains no single-person crops.
    pooled = []
    for i in np.unique(labels):
        group = labels == i
        if group.sum() >= 10:
            average = norm[group].mean(0)
            pooled.append(average/np.maximum(_rms(average, mask), .50))
    if len(pooled) < 4:
        raise ValueError("Insufficient populated modes")
    return np.float32(pooled)


def fit(images, landmarks):
    if len(images) != len(landmarks) or len(images) < 160:
        raise ValueError("Need paired training crops and landmark arrays")
    eye, lip = _windows()
    samples = np.stack([_bands(pic, p) for pic, p in zip(images, landmarks)])
    values = np.stack([geometry.measurements(p) for p in landmarks])
    shape = (values-np.median(values, axis=0))/np.maximum(values.std(0), 2.)
    return (_cluster(samples[:, :2], eye, shape[:, :1], 24),
            _cluster(samples[:, 2:], lip, shape[:, 4:], 24))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        banks = data['eyes'], data['mouth']
        if data['version'].item() != 1:
            raise ValueError("Unsupported appearance basis")
    for p, n in zip(banks, (2, 1)):
        if (p.ndim != 4 or not 4 <= len(p) <= 24 or p.shape[1:] != (n, 32, 48)
                or p.dtype != np.float32 or not np.isfinite(p).all() or np.abs(p).max() > 20.):
            raise ValueError("Invalid feature modes")
    return banks


def _spread(fields, errors, count):
    """First minimize camera error, then cover different plausible contours."""
    values = np.asarray(fields, np.float32).reshape(len(fields), -1)
    costs = np.asarray(errors, np.float64)
    weight = 1./(1.+np.maximum(0., costs-costs.min())/max(1., float(np.median(costs))))
    selected = [int(costs.argmin())]
    gap = np.full(len(costs), np.inf)
    while len(selected) < count:
        delta = values-values[selected[-1]]
        gap = np.minimum(gap, np.mean(delta*delta, axis=1))
        priority = gap*weight**2
        if priority.max() < 1.e-6:
            break
        selected.append(int(priority.argmax()))
    return selected


def _bytes(x):
    return np.uint8(np.rint(np.clip(x, 0., 255.)))


def _alternatives(raw, base, src, frames, mask, modes):
    # Fit both eyes together with a single lighting scale per eye. A mode
    # may displace a feature by one guide pixel in either direction.
    scale = np.clip(_rms(src, mask), 13., 42.)
    camera = joint.BlockMeanCamera(128//len(raw))
    fields, errors = [], []
    for patch in modes:
        target = patch*scale*1.16
        best = np.inf
        for dy in (0., -1., 1.):
            shift = np.float32([[1., 0., 0.], [0., 1., dy]])
            delta = np.zeros((128, 128), np.float32)
            for a, b, frame in zip(target, src, frames):
                signal = cv2.warpAffine(a, shift, (48, 32), flags=cv2.INTER_CUBIC)
                delta += cv2.warpAffine(mask*(signal-b), frame, (128, 128), flags=cv2.INTER_CUBIC)
            photo = _bytes(base+delta[..., None])
            residual = np.float32(camera.forward(photo))-raw
            loss = float(np.sum(residual**2))+.008*float(np.sum(delta**2))*(len(raw)/128.)**2
            if loss < best:
                best, change = loss, delta
        fields.append(change)
        errors.append(best)
    return [fields[i] for i in _spread(fields, errors, 4)]


def guides(raw, center, points, banks):
    """Generate coupled proposals before the final pass through the image prior."""
    base = cv2.resize(center, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    bands = _bands(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), points)
    frames = list(_frames(points))
    eye, lip = _windows()
    top = _alternatives(raw, base, bands[:2], frames[:2], eye, banks[0])
    bottom = _alternatives(raw, base, bands[2:], frames[2:], lip, banks[1])
    # Pair contours rather than averaging them across incompatible appearances.
    for j in range(max(len(top), len(bottom))):
        delta = top[j % len(top)]+bottom[j % len(bottom)]
        if np.abs(delta).max() < 1.:
            continue
        draft = _bytes(base+delta[..., None])
        active = cv2.dilate(np.minimum(1., np.abs(delta)/6.), np.ones((5, 5), np.uint8))
        mask = cv2.resize(cv2.GaussianBlur(active, (0, 0), 1.5), (512, 512))[..., None]
        yield cv2.resize(draft, (512, 512), interpolation=cv2.INTER_CUBIC), mask


def proposals(raw, center, cost, infer, encode, decode, banks):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center)
            or not np.isfinite(cost) or cost < 0.):
        raise ValueError("Invalid observation, baseline or replay cost")
    points = geometry.locate(center, infer)
    try:
        geometry.frame(points)
    except ValueError:
        return
    identity = generator.grid((), (0., 0., 0.))
    for j, (guide, mask) in enumerate(guides(raw, center, points, banks)):
        pic = decode((*encode(guide), identity))
        if pic.shape != center.shape or pic.dtype != np.uint8:
            raise ValueError("Invalid reconstructed face")
        delta = mask*(np.float32(pic)-center)
        for gain in (1., .85, .7, .55, .4):
            image = _bytes(center+gain*delta)
            loss = float(np.mean((np.float32(camera.forward(image))-raw)**2)**.5)
            if loss**2 <= 2.*cost**2:
                restored = camera.project_smooth(raw, image)
                if not camera.contains(raw, restored):
                    raise ArithmeticError("Camera mismatch")
                yield restored, loss, dict(mode=j, gain=gain)
                break


def expand(raw, parents, errors, learned):
    """Pair a learned region with a previously generated appearance from the same input."""
    import portrait_feature_completion as completion
    import portrait_region_medoid as regions

    camera = joint.BlockMeanCamera(512//joint._side(raw))
    additions = list(learned)
    first = len(parents)
    images = [*parents, *(pic for pic, _, _ in additions)]
    costs = np.asarray([*errors, *(err for _, err, _ in additions)], np.float64)
    if (not 1 <= first <= 17 or len(additions) > 4 or costs.shape != (len(images),)
            or not np.isfinite(costs).all() or np.any(costs < 0.) or
            any(p.shape != (512, 512, 3) or p.dtype != np.uint8 or
                not camera.contains(raw, p) for p in images)):
        raise ValueError("Expected compatible original and learned proposals")
    if not additions:
        return
    budget = 2.*costs[0]**2
    if np.any(costs[first:]**2 > budget):
        raise ValueError("Learned proposal exceeds replay limit")
    yield from additions
    upper, _, lower = regions.distances(images)
    # Cover the largest remaining gaps in the product of the two contour sets.
    # A bridge must have a new parent on exactly one side.
    eligible = np.flatnonzero(costs**2 <= budget)
    pairs = [(int(j), int(k)) for j in eligible for k in eligible if (j < first) != (k < first)]
    a, b = np.array(pairs).T
    missing = np.maximum(upper[a][:, eligible], lower[b][:, eligible]).min(axis=1)
    for _ in range(4):
        while missing.max() > .05:
            idx = int(missing.argmax())
            missing[idx] = 0.
            i, j = pairs[idx]
            mix = completion.assemble(images, (i, i, j))
            gap = np.float32(camera.forward(mix))-raw
            loss = float(np.hypot(max(costs[i], costs[j]), np.mean(gap**2)**.5))
            if loss**2 > budget:
                continue
            output = camera.project_smooth(raw, mix) if gap.any() else mix
            if not camera.contains(raw, output):
                raise ArithmeticError("Crossed appearance failed replay")
            yield output, loss, dict(upper=i, lower=j)
            missing = np.minimum(missing, np.maximum(upper[a, i], lower[b, j]))
            break
        else:
            break
