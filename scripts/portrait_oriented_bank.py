"""Learn seven-sample motion inversion in the local coordinate system of the blur."""
import cv2
import numpy as np

from portrait_blind_path import edge_path
from portrait_patch_motion import forward


def features(y, grid, field):
    if (y.shape != (192, 192) or grid.shape != field.shape or field.ndim != 3
            or field.shape[2] != 2 or not all(p.dtype == np.float32 and np.isfinite(p).all()
                                            for p in (grid, field, y))):
        raise ValueError("Expected finite 192px luma and matching xy grids")
    length = np.linalg.norm(field, axis=2)
    unit = field/np.maximum(.01, length)[..., None]
    unit[length < .01] = (1., 0.)
    normal = np.stack([-unit[..., 1], unit[..., 0]], 2)
    def read(coords):
        return cv2.remap(y, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    center = read(grid)
    stride = unit*np.maximum(1., length/10.)[..., None]
    values = [read(grid+u*stride+v*normal)-center
              for v in (-3, -1, 0, 1, 3) for u in range(-10, 11) if u or v]
    x = np.stack(values, 2)
    scale = np.sqrt(16.+np.mean(x*x, 2))
    return np.concatenate([x/scale[..., None], (length/16.)[..., None]], 2), scale


def synthesize(y, vector):
    if y.shape != (192, 192) or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("Expected a finite luma crop")
    v = np.asarray(vector, dtype='f')
    if v.shape != (2,) or not np.isfinite(v).all():
        raise ValueError("Expected a finite vector")
    grid = np.indices(y.shape, dtype='f')[::-1].transpose(1, 2, 0)
    frames = np.stack([cv2.remap(y, grid+v*(j/6.), None, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101) for j in range(-3, 4)])
    return frames.mean(0), frames[::2]


def proposals(raw, banks, gain=1.):
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8 or not 0 < gain <= 2:
        raise ValueError("Expected BGR8 and positive gain up to two")
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    y = cv2.resize(g, (192, 192), interpolation=cv2.INTER_AREA)
    field = edge_path(cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA))
    field = cv2.resize(field, (192, 192))*(.75*gain)
    grid = np.indices(y.shape, dtype='f')[::-1].transpose(1, 2, 0).copy()
    results = [np.zeros((192, 192, 4), 'f') for _ in banks]
    for sign in (1, -1):
        x, scale = features(y, grid, field*sign)
        for acc, bank in zip(results, banks):
            out = forward(x.reshape(-1, 105), bank)[2].reshape(acc.shape)
            acc += .5*out[:, :, ::sign]*scale[..., None]
    for result in results:
        delta = cv2.resize(result, (512, 512), interpolation=cv2.INTER_CUBIC)
        yield [np.clip(np.rint(raw+np.clip(z, -72., 72.)[..., None]), 0, 255).astype('uint8')
               for z in cv2.split(delta)]