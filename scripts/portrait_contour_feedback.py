"""Re-measure rendered faces before accepting or correcting a contour hypothesis."""
import cv2
import numpy as np

import portrait_contour_model as model
import portrait_joint_heads as joint
import portrait_shape_atlas as atlas
import portrait_shape_statistics as stats


def _feature(points):
    # Compare both the relative geometry and where features actually fall.
    shape = stats.measurements(points)/atlas.SCALES
    return np.r_[shape/np.sqrt(6.), (points[33:96].ravel()-256.)/(9.*np.sqrt(126.))]


def _complete(anchor, contour):
    points = np.array(anchor, dtype=np.float64)
    points[33:96] = contour
    return points


def targets(raw, anchor, fitted, count):
    """Cover the estimated conditional distribution with complete contours."""
    if not isinstance(count, int) or not 1 <= count <= 12:
        raise ValueError("Expected a budget of 1 to 12")
    mean = model.forecast(raw, fitted)
    center = _complete(anchor, mean)
    root = _feature(anchor)
    baseline = _feature(center)
    examples, features = [], []
    # The regression may miss an unusual expression. Preserve a second
    # distribution around the observed reconstruction and probe both signs
    # of the discrepancy instead of forcing every hypothesis toward the mean.
    origin = anchor[33:96]
    discrepancy = np.clip(origin-mean, -18., 18.)
    for delta, location in ((d, loc) for d in fitted['residuals'] for loc in (mean, origin)):
        points = _complete(anchor, location+delta)
        try:
            feature = _feature(points)
        except ValueError:
            continue
        examples.append(points)
        features.append(feature)
    if len(features) < 4:
        raise ValueError("Insufficient plausible calibration samples")
    samples = np.stack(features)
    # Exclude gross extrapolations from the proposal pool only. All valid
    # samples contribute to the coverage cost, including the outliers.
    radius = np.linalg.norm(samples-baseline, axis=1)
    eligible = radius <= np.quantile(radius, .96)
    nearest = np.minimum(np.sum((samples-root)**2, 1), radius**2)
    chosen = [center]
    if count > 1:
        opposite = _complete(anchor, origin+.68*discrepancy)
        try:
            beyond = _feature(opposite)
        except ValueError:
            beyond = root
        if np.linalg.norm(beyond-root) >= .4:
            chosen.append(opposite)
            nearest = np.minimum(nearest, np.sum((samples-beyond)**2, 1))
    tail = max(1, len(samples)//10)
    distance = np.maximum(0., (samples*samples).sum(1)[:, None]+
                          (samples*samples).sum(1)-2.*(samples@samples.T))
    for _ in range(count-len(chosen)):
        eligible &= nearest > .16
        if not eligible.any():
            break
        candidate = np.minimum(distance, nearest)
        loss = candidate.mean(1)+.65*np.partition(candidate, -tail, axis=1)[:, -tail:].mean(1)
        j = int(np.argmin(np.where(eligible, loss, np.inf)))
        chosen.append(examples[j])
        nearest = candidate[j]
    return chosen


def _kernel(z):
    return .65*np.exp(-z/(2.*12.**2))+.35*np.exp(-z/(2.*30.**2))


def _basis(source):
    p = np.asarray(source[33:96], dtype=np.float32)
    # Keep the coarse field cheap and evaluate the full map only once.
    grid = np.indices((128, 128), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    y, x = (4.*grid+1.5).transpose(2, 0, 1)[::-1]
    phi = _kernel((x[..., None]-p[:, 0])**2+(y[..., None]-p[:, 1])**2)
    gram = _kernel(np.sum((p[:, None]-p[None])**2, axis=2))
    return grid, phi.reshape(-1, len(p)), gram+.0625*np.eye(len(p))


def _warp(pic, basis, displacement):
    grid, phi, gram = basis
    length = np.linalg.norm(displacement, axis=1, keepdims=True)
    shift = displacement/np.maximum(1., length/27.)
    coefficients = np.linalg.solve(gram, shift)
    velocity = (phi@np.float32(coefficients)).reshape(grid.shape)
    # Integrate backwards. Back off on the velocity if local area would
    # shrink too far or folds would appear in the actual resampling grid.
    for strength in (1., .76, .52, .33):
        move = velocity*(-strength/64.)
        for _ in range(4):
            move += cv2.remap(move, grid+move, None, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        delta = 4.*cv2.resize(move, (512, 512), interpolation=cv2.INTER_LINEAR)
        vertical, horizontal = np.diff(delta, axis=0)[:, :-1], np.diff(delta, axis=1)[:-1]
        det = (1.+horizontal[..., 0])*(1.+vertical[..., 1])-horizontal[..., 1]*vertical[..., 0]
        if det.min() >= .38 and det.max() <= 2.65:
            xy = np.indices((512, 512), dtype=np.float32)[::-1].transpose(1, 2, 0)
            return cv2.remap(pic, xy+delta, None, cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    return None


def render(raw, pic, anchor, fitted, infer, *, count=6, exact=True, retries=2):
    """Generate once per target, then correct the largest observed misses.

    Always resample the original anchor, including on a retry. An update
    replaces its first attempt only if the measured target error decreases.
    """
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8 or (exact and not camera.contains(raw, pic)):
        raise ValueError("Expected a compatible 512px BGR8 face")
    if not isinstance(retries, int) or not 0 <= retries <= 12:
        raise ValueError("Invalid correction budget")
    goals = targets(raw, anchor, fitted, count)
    basis = _basis(anchor)

    def attempt(goal, move):
        image = _warp(pic, basis, move)
        if image is None:
            return None
        error = float(np.mean((np.float32(camera.forward(image))-raw)**2)**.5)
        if exact:
            image = camera.project_smooth(raw, image)
            if not camera.contains(raw, image):
                raise ArithmeticError("Contour replay failed")
        pts = stats.locate(image, infer)
        try:
            distance = float(np.linalg.norm(_feature(goal)-_feature(pts)))
        except ValueError:
            return None
        return image, pts, error, distance

    attempts = {}
    for i, goal in enumerate(goals):
        move = 1.22*(goal-anchor)[33:96]
        first = attempt(goal, move)
        if first is not None:
            attempts[i] = first, move
    order = sorted(attempts, key=lambda i: -attempts[i][0][-1])
    for i, (first, move) in attempts.items():
        best = first
        retried = i in order[:retries] and first[-1] > .15
        if retried:
            residual = (goals[i]-first[1])[33:96]
            second = attempt(goals[i], move+.95*residual)
            if second is not None and second[-1] < first[-1] and second[2] <= max(1., 1.45*first[2]):
                best = second
        info = dict(target=i, before=first[-1], after=best[-1], retry=retried)
        yield (*best[:3], info)
