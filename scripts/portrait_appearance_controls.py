"""Steer localized gaze, brow, upper lip and mouth detail in the restoration decoder."""
import cv2
import numpy as np

import portrait_generator_shapes as generator
import portrait_joint_heads as joint
import portrait_semantic_fit as fit
import portrait_shape_statistics as geometry
from portrait_semantic_decoder import SIGNS


def attributes(pic, points):
    """Four appearance proxies. Darkness or texture alone cannot establish facial hair."""
    eyes, u, v, scale = geometry.frame(points)
    gaze = np.mean((points[96:98]-eyes)@u)/scale
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = np.abs(y-cv2.GaussianBlur(y, (0, 0), 2.))

    def region(centers, dy, width, height, channel=y):
        cx, cy = np.meshgrid(np.arange(-width, width+1), np.arange(dy-height, dy+height+1))
        grid = (cx[..., None]*u+cy[..., None]*v)*scale
        coords = np.concatenate([grid+p for p in centers], axis=0).astype(np.float32)
        return cv2.remap(channel, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    brows = [points[start:start+9].mean(0) for start in (33, 42)]
    contrast = region(brows, -19, 21, 5).mean()-region(brows, 0, 21, 5).mean()
    # Sample between the nose and upper lip, avoiding the lip boundary.
    above = [points[79]+side*22.*scale*u for side in (-1, 1)]
    skin = region(above, -14, 12, 6)
    roughness = region(above, -14, 12, 6, detail).mean()
    chin = region([points[85]], 17, 25, 6)
    texture = roughness + .04*(chin.mean()-skin.mean())
    inner = region([(points[90]+points[94])*.5], 0, 18, 3)
    brightness = inner.mean()-.5*(skin.mean()+chin.mean())
    return np.array([gaze, contrast, texture, brightness], np.float64)


def predictors(pic, points):
    return np.r_[attributes(pic, points), fit.predictors(pic, points)]


def weights(records):
    x = np.asarray(records, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 21 or len(x) < 36 or not np.isfinite(x).all():
        raise ValueError("Expected at least 36 valid appearance records")
    z = np.clip((x-x.mean(0))/np.maximum(x.std(0), 1.e-4), -2.5, 2.5)
    z -= z.mean(0)
    beta = np.linalg.solve(z.T@z+.12*len(x)*np.eye(z.shape[1]), z.T)
    # Keep a partial association with eye opening and visible teeth.
    controls = beta[:4].copy()
    controls[1] -= .35*beta[4]
    controls[3] += .65*beta[8]
    return controls.astype(np.float32)


def load(path):
    expected = [(4, 16, 512)]
    for size in (8, 16, 32, 64, 128):
        expected.extend([(4, 128 if size == 128 else 256, size, size)]*2)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {f'a{i}' for i in range(len(expected))}:
            raise ValueError("Expected a model trained with --appearance")
        tensors = tuple(f[f'a{i}'] for i in range(len(expected)))
    if any(a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all()
           for a, shape in zip(tensors, expected)):
        raise ValueError("Invalid appearance control tensors")
    return tensors


def regions(side):
    y, x = (np.indices((side, side), dtype=np.float32)+.5)*(512./side)
    eye_x = abs(x-256.)-64.
    iris = (eye_x/46.)**2+((y-241.)/27.)**2
    brows = (eye_x/60.)**2+((y-210.)/29.)**2
    upper = ((x-256.)/74.)**2+((y-340.)/32.)**2
    lips = ((x-256.)/74.)**2+((y-370.)/36.)**2
    return np.exp(-.72*np.stack([iris, brows, upper, lips]))[:, None]


def localize(directions):
    scale = np.zeros((1, 16, 1), dtype=np.float32)
    scale[:, 5:13] = .28
    yield directions[0]*scale
    for tensor in directions[1:]:
        side = tensor.shape[-1]
        yield tensor*regions(side)*min(1., side/16.)


def steer(features, local, signs):
    coeff = np.float32(signs)*np.float32([2.75, 2.25, 2.65, 1.90])
    adjusted = [base+np.tensordot(coeff, slope, axes=1)
                for base, slope in zip(features[:11], local, strict=True)]
    return (*adjusted, *features[11:])


def render(raw, center, features, directions, decode):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center):
        raise ValueError("The anchor must reproduce the observation")
    local = tuple(localize(directions))
    identity = generator.grid((), (0., 0., 0.))
    mask = np.clip((regions(512).max(axis=0)[0]-.10)*2.4, 0., 1.)
    mask = (mask*mask*(3.-2.*mask))[..., None]
    for signs in SIGNS:
        pic = decode((*steer(features, local, signs), identity))
        if pic.shape != center.shape or pic.dtype != np.uint8:
            raise ValueError("Expected aligned decoder output")
        mixed = np.uint8(np.rint(center+mask*(np.float32(pic)-center)))
        cost = float(np.mean((np.float32(camera.forward(mixed))-raw)**2)**.5)
        yield camera.project_smooth(raw, mixed), cost
