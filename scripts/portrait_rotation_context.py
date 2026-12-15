"""Compare stationary estimates across eight grid symmetries using one fitted network."""
import numpy as np

from portrait_context_pair import predict


def orientations(raw, kernel, weights):
    members = []
    for reflect in (False, True):
        for turns in range(4):
            def transform(image):
                rotated = np.rot90(image, turns)
                return np.ascontiguousarray(rotated[:, ::-1] if reflect else rotated)
            y = predict(transform(raw), transform(kernel), weights)
            if reflect:
                y = y[:, :, ::-1]
            members.append(np.rot90(y, -turns, axes=(1, 2)))
    return np.stack(members)


def extrapolations(raw, kernel, weights, base):
    stack = orientations(raw, kernel, weights)
    locations = [stack.mean(axis=0), np.median(stack, axis=0)]
    for j, (a, b) in enumerate(locations):
        for gain in (.5, 1.):
            for t in (0., 1., 1.5, 2., 2.5):
                yield f'consensus/{j}/{gain}/{t}', base + gain*(a + t*(b-a) - base)
    for i, (a, b) in enumerate(stack):
        for t in (1.5, 2.):
            yield f'symmetry/{i}/{t}', base + .5*(a + t*(b-a) - base)


def separate_strengths(base, pair, foreground):
    """Use separate endpoint extrapolations on facial features and surroundings."""
    if (base.ndim != 3 or base.shape[-1] != 3 or pair.shape != (2, *base.shape)
            or foreground.shape != (*base.shape[:2], 1) or not np.isfinite(foreground).all()
            or not np.isfinite(pair).all() or foreground.min() < 0 or foreground.max() > 1):
        raise ValueError("Expected a pair aligned to a finite regional mask")
    a, b = pair
    for inside in (1.5, 2., 2.5):
        central = .5 * (a + inside*(b-a) - base)
        for outside in (1., 2., 3.):
            for gain in (.25, .5, .75, 1.):
                edge = gain * (a + outside*(b-a) - base)
                yield f"region/{inside}/{outside}/{gain}", base + foreground*central + (1.-foreground)*edge
