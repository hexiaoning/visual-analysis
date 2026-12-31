"""Non-uniform exposure hypotheses derived from a single measured motion field."""
import cv2
import numpy as np

from portrait_blind_path import edge_path, sample, smooth


def paths(field, acceleration, curvature):
    """Seven phases with fixed end-to-end travel and zero mean displacement."""
    if (field.ndim != 3 or field.shape[2] != 2 or field.dtype != np.float32
            or not np.isfinite(field).all() or not -.95 <= acceleration <= .95
            or not -1. <= curvature <= 1.):
        raise ValueError("Invalid velocity field, acceleration or curvature")
    normal = np.stack([-field[..., 1], field[..., 0]], -1)
    bend = acceleration*field+curvature*normal
    return np.stack([t*field+(t*t-1./9.)*bend for t in (-.5, -1/3, -1/6, 0., 1/6, 1/3, .5)])


def invert(y, trajectory, steps=9):
    """Backproject through seven distinct offsets with a two-step inverse map."""
    if (y.shape != (256, 256) or trajectory.shape != (7, 256, 256, 2)
            or not all(x.dtype == np.float32 and np.isfinite(x).all() for x in (y, trajectory))
            or type(steps) is not int or not 1 <= steps <= 40):
        raise ValueError("Expected finite half-resolution luma and seven paths")
    grid = np.indices(y.shape, dtype='f')[::-1].transpose(1, 2, 0).copy()
    forward = grid+trajectory
    reverse = [grid-sample(p, grid-p) for p in trajectory]
    latent = y.copy()
    for _ in range(steps):
        error = y-sum(sample(latent, m) for m in forward)/7.
        latent += sum(sample(error, m) for m in reverse)*(.175)
        latent -= .12*(latent-smooth(latent, .8))
        latent = y+np.clip(latent-y, -65., 65.)
    return latent


def hypotheses(raw, scale=1.):
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or not 0. < scale <= 2.:
        raise ValueError("Expected a 512px BGR8 exposure and positive scale up to 2")
    y = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f'), (256, 256),
                   interpolation=cv2.INTER_AREA)
    field = edge_path(y)*scale
    grid = np.indices((512, 512), dtype='f')[::-1].transpose(1, 2, 0)
    for acceleration, curvature in ((0., 0.), (.85, 0.), (-.85, 0.), (0., .95), (0., -.95)):
        trajectory = paths(field, acceleration, curvature)
        latent = invert(y, trajectory)
        change = cv2.resize(latent-y, (512, 512), interpolation=cv2.INTER_CUBIC)
        image = np.clip(np.rint(raw+change[..., None]), 0, 255).astype('uint8')
        yield [sample(image, grid+cv2.resize(p, (512, 512))*2.) for p in trajectory[::2]]