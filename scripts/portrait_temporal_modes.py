"""Learn local time-dependent detail given a common observation and a motion hypothesis."""
import cv2
import numpy as np

from portrait_patch_motion import forward
from portrait_quantile_grid import patches, basis, synthesize
from portrait_preimage import BlockMeanCamera


def sequence_targets(frames):
    """Estimate local displacement labels from training material only."""
    if frames.shape != (4, 192, 192) or frames.dtype != np.float32 or not np.isfinite(frames).all():
        raise ValueError("Expected four finite luma frames")
    obs = frames.reshape(4, 32, 6, 32, 6).mean((0, 2, 4))
    x, scale = patches(obs)
    motion, residual = [], []
    for frame in frames:
        # Remove changes in block means so only sub-block information is supervised.
        diff = frame-cv2.resize(frame.reshape(32, 6, 32, 6).mean((1, 3)),
                                (192, 192), interpolation=cv2.INTER_CUBIC)
        rows = np.lib.stride_tricks.sliding_window_view(np.pad(diff, 3, mode='reflect'),
                                                        (12, 12))[::6, ::6]
        residual.append((rows.reshape(1024, 144)@basis().T)/scale[:, None])
        flow = cv2.calcOpticalFlowFarneback(frames.mean(0), frame, None, .5, 4, 19, 4, 7, 1.5, 0)
        motion.append(cv2.resize(flow, (32, 32), interpolation=cv2.INTER_AREA).reshape(-1, 2))
    motion = np.stack(motion)
    code = np.clip((motion-motion.mean(0))/4., -2., 2.)
    return np.concatenate([np.broadcast_to(x, (4, 1024, 49)), code], 2), np.stack(residual)


def sequence_loss(prediction, target):
    """Penalize errors in both mean structure and the changes across each quartet."""
    if (prediction.shape != target.shape or prediction.ndim != 3
            or prediction.shape[1:] != (4, 20) or not len(prediction)
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
        raise ValueError("Expected B x 4 x 20 finite arrays")
    error = prediction-target
    changes = error-error.mean(1, keepdims=True)
    return (.5*float(np.mean(error**2+2.*changes**2)),
            (error+2.*changes)/prediction.size)


def trajectories(observation, weights, radius=1.):
    """Render the centre and eight evenly spaced displacement hypotheses."""
    if observation.shape != (32, 32, 3) or observation.dtype != np.uint8 or not 0 < radius <= 2:
        raise ValueError("Expected a BGR8 grid and radius up to two")
    x, scale = patches(cv2.cvtColor(observation.astype('f'), cv2.COLOR_BGR2GRAY))
    base = cv2.resize(observation.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    camera = BlockMeanCamera(16)
    directions = [(0., 0.)]+[(radius*np.cos(t), radius*np.sin(t))
                            for t in np.arange(8)*np.pi/4.]
    for direction in directions:
        z = np.concatenate([x, np.broadcast_to(np.float32(direction), (len(x), 2))], 1)
        coeff = forward(z, weights)[2]*scale[:, None]
        detail = cv2.resize(synthesize(coeff), (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = np.rint(np.clip(base+detail[..., None], 0., 255.)).astype('uint8')
        yield camera.project_smooth(observation, draft)


def textured(observation, outlines, texture, travel, radius=1.25):
    """Share a single texture estimate. Move only its fine detail between directions."""
    if (observation.shape != (32, 32, 3) or observation.dtype != np.uint8
            or len(outlines) != 9 or not 0 <= travel <= 12. or not .5 <= radius <= 4.):
        raise ValueError("Expected one observation, nine modes and bounded detail motion")
    camera = BlockMeanCamera(16)
    if not all(p.shape == (512, 512, 3) and p.dtype == np.uint8 and camera.contains(observation, p)
               for p in [texture, *outlines]):
        raise ValueError("Every input must reproduce the observation")
    residual = texture.astype('f')-outlines[0]
    high = residual-cv2.GaussianBlur(residual, (0, 0), radius)
    for j, p in enumerate(outlines):
        t = (j-1)*np.pi/4.
        r = travel if j else 0.
        affine = np.float32([[1, 0, r*np.cos(t)], [0, 1, r*np.sin(t)]])
        layer = cv2.warpAffine(high, affine, (512, 512), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT_101)
        draft = np.rint(np.clip(p+layer, 0., 255.)).astype('uint8')
        yield camera.project_smooth(observation, draft)