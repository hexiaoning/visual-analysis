"""Joint local facial warps with exact replay and a protected exterior."""

import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_replay_feedback import PARTS, compensation_field, remap_compensation


def _part_windows(source, target):
    for region in PARTS:
        points = np.concatenate((source[region], target[region]))
        low, high = points.min(axis=0), points.max(axis=0)
        yield (low + high) * .5, np.maximum((high - low) * .5 + [8., 8.], [13., 11.])


def joint_part_replay(camera, observation, anchor, observed, desired, *, anisotropic=False):
    """Warp four parts together and project only their union to camera bins.

    A complete rectangular group of camera blocks is processed so that each
    block has one integer projection. Pixels beyond the soft part windows
    retain their anchor values, even within an affected block.
    Independent axes of stretch can be enabled for changes in aperture.
    """
    photo, raw = np.asarray(anchor), np.asarray(observation)
    source, target = np.asarray(observed, np.float32), np.asarray(desired, np.float32)
    if (photo.ndim != 3 or photo.dtype != np.uint8 or photo.shape[-1] != 3
            or source.shape != target.shape or source.ndim != 2 or source.shape[0] < 96 or source.shape[1] != 2
            or not np.isfinite(source).all() or not np.isfinite(target).all() or not camera.contains(raw, photo)):
        raise ValueError('Expected exact BGR8 replay and finite matching facial landmarks')
    moving = [np.any(source[part] != target[part]) for part in PARTS]
    if not any(moving):
        return photo.copy()

    windows = list(_part_windows(source, target))
    active_windows = [window for window, edit in zip(windows, moving, strict=True) if edit] if anisotropic else windows
    n = camera.scale
    height, width = photo.shape[:2]
    starts = np.array([centre - 1.6 * radius for centre, radius in active_windows]).min(axis=0)
    stops = np.array([centre + 1.6 * radius for centre, radius in active_windows]).max(axis=0)
    x0, y0 = np.clip(np.floor(starts / n), 0, [width // n, height // n]).astype(int) * n
    x1, y1 = np.clip(np.ceil(stops / n), 0, [width // n, height // n]).astype(int) * n
    if min(x1 - x0, y1 - y0) < 2:
        raise ValueError('Facial landmarks must overlap the camera frame')
    region = np.s_[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    masks = []
    for ((x, y), (w, h)), edit in zip(windows, moving, strict=True):
        if anisotropic and not edit:
            masks.append(np.zeros((y1 - y0, x1 - x0), np.float32))
            continue
        distance = np.hypot((xx - x) / w, (yy - y) / h)
        alpha = np.clip((1.6 - distance) / .6, 0., 1.).astype(np.float32)
        masks.append(alpha**2 * (3. - 2. * alpha))
    support = np.stack(masks)
    offset = np.array([x0, y0], np.float32)
    warp = compensation_field(photo[region].shape[:2], source - offset, target - offset, support,
                              strength=1., translation_limit=9., anisotropic=anisotropic)
    draft = remap_compensation(photo[region], warp, interpolation=cv2.INTER_LINEAR)
    locked = support.max(axis=0) == 0.
    draft[locked] = photo[region][locked]
    low, high = camera.bounds(raw)
    blocks = np.s_[y0 // n:y1 // n, x0 // n:x1 // n]
    image = photo.copy()
    image[region] = BlockMeanCamera(n).project_smooth_sum_intervals(draft, low[blocks], high[blocks], preserve=locked)
    return image


def eye_translation_hypotheses(camera, observation, anchor, observed, *, distance=2.4):
    """Move both eyes together along each axis and retain exact observation replay."""
    if (isinstance(distance, (bool, np.bool_)) or not np.isfinite(distance)
            or not 0 < distance <= 9):
        raise ValueError("Expected an eye displacement between zero and nine pixels")
    points = np.asarray(observed, dtype=np.float32)
    for name, displacement in (("left", (-distance, 0.)), ("right", (distance, 0.)),
                               ("up", (0., -distance)), ("down", (0., distance))):
        desired = points.copy()
        offset = np.asarray(displacement, dtype=np.float32)
        for eye in PARTS[:2]:
            desired[eye] += offset
        yield name, joint_part_replay(camera, observation, anchor, points, desired, anisotropic=True)
