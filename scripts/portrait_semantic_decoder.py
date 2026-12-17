"""Change local expression conditioning in GFPGAN while preserving the observed image."""
import numpy as np

import portrait_joint_heads as joint
import portrait_generator_shapes as generator
import portrait_texture_polish as polish


# Balanced contrasts and their opposites. The first four rows are orthogonal.
BASIS = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))
SIGNS = BASIS+tuple(tuple(-v for v in row) for row in BASIS)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        directions = tuple(f[f'd{i}'] for i in range(9))
    expected = [(4, 16, 512)] + [(4, 256, size, size) for size in (8, 16, 32, 64) for _ in range(2)]
    if any(a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all()
           for a, shape in zip(directions, expected)):
        raise ValueError("Invalid fitted expression directions")
    return directions


def _regions(side):
    y, x = (np.indices((side, side), dtype=np.float32)+.5)*(512./side)
    eye = ((abs(x-256.)-64.)/63.)**2+((y-233.)/43.)**2
    nose = ((x-256.)/51.)**2+((y-299.)/44.)**2
    lips = ((x-256.)/85.)**2+((y-364.)/49.)**2
    return np.exp(-.8*np.stack([eye, nose, lips, lips]))[:, None]


def localize(directions):
    # Do not change the earliest style layers or the final high-resolution features.
    mask = np.zeros((1, 16, 1), dtype=np.float32)
    mask[:, 4:11] = .24
    yield directions[0]*mask
    for i, features in enumerate(directions[1:]):
        yield features*_regions(features.shape[-1])*(.55 if i < 2 else 1.)


def steer(features, local, signs):
    coeff = np.float32(signs)*np.float32([1.65, 1.45, 1.20, 1.25])
    adjusted = []
    for base, slopes in zip(features[:9], local, strict=True):
        delta = np.tensordot(coeff, slopes, axes=1)
        adjusted.append(base+delta)
    return (*adjusted, *features[9:])


def render(raw, center, features, directions, decode):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("The anchor must reproduce the observation")
    local = tuple(localize(directions))
    identity = generator.grid((), (0., 0., 0.))
    mask = polish.support()
    for signs in SIGNS:
        pic = decode((*steer(features, local, signs), identity))
        if pic.shape != center.shape or pic.dtype != np.uint8:
            raise ValueError("Expected aligned decoder output")
        mixed = np.uint8(np.rint(mask*pic+(1.-mask)*center))
        cost = float(np.mean((np.float32(camera.forward(mixed))-raw)**2)**.5)
        yield camera.project_smooth(raw, mixed), cost
