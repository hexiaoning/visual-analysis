"""Single-observation motion hypotheses trained with coherent patch assignments."""
import numpy as np

from portrait_patch_motion import forward, patches


def branch_loss(prediction, target, block=16, shared=.12):
    """Choose one head for a spatial block at all four exposure times.

    A shared squared-error term also updates non-winning heads. At ties
    return the average of the gradients of the minimizing branches.
    """
    if (type(block) is not int or block < 1 or not 0 <= shared <= 1
            or prediction.ndim != 2 or prediction.shape[1] != 12
            or target.shape != (len(prediction), 4) or not len(target)
            or len(target) % block or not np.isfinite(prediction).all()
            or not np.isfinite(target).all()):
        raise ValueError("Expected complete spatial blocks with three finite four-state predictions")
    delta = (prediction.reshape(-1, block, 3, 4)
             - target.reshape(-1, block, 1, 4))
    costs = np.mean(delta**2, axis=(1, 3))
    winners = costs == costs.min(axis=1, keepdims=True)
    weights = winners.astype(delta.dtype)/winners.sum(axis=1, keepdims=True).astype(delta.dtype)
    weights = (1.-shared)*weights + shared/3.
    loss = float(np.sum(weights*costs)/len(costs))
    gradient = 2.*delta*weights[:, None, :, None]/target.size
    return loss, gradient.reshape(prediction.shape), costs


def alternatives(observed, forecast, weights):
    """Preserve each learned head across the entire image and sequence."""
    y, x = np.indices((192, 192))
    samples, scale = patches(observed, forecast, y.ravel(), x.ravel())
    outputs = forward(samples, weights)[2]
    if outputs.shape != (192*192, 12) or not np.isfinite(outputs).all():
        raise ValueError("Expected three four-state heads")
    delta = (outputs*scale[:, None]).T.reshape(3, 4, 192, 192)
    return forecast[None] + delta


def measured_features(pictures, support):
    """Compute equally weighted gradient descriptors on measured regions only.

    Exclude interpolated boundaries and the entire Gaussian/Sobel footprint.
    A missing region yields no descriptor, not a reduced-region pass.
    """
    import cv2

    if support.shape != (512, 512) or not np.isfinite(support).all():
        raise ValueError("Expected a finite support map")
    good = cv2.erode((support == 1).astype(np.uint8), np.ones((17, 17), np.uint8))
    result = []
    for image in pictures:
        if image.shape != (512, 512, 3) or image.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR8 images")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        smooth = cv2.GaussianBlur(gray, (15, 15), 1.6)
        gradients = np.stack([cv2.Sobel(smooth, -1, j, 1-j) for j in (0, 1)], 2)
        parts = []
        for x, y, width in ((128, 192, 128), (256, 192, 128),
                            (196, 268, 120), (176, 330, 160)):
            region = np.s_[y:y+88, x:x+width]
            mask = good[region].astype(bool)
            if not mask.any():
                raise ValueError("Missing observed facial region")
            values = gradients[region][mask].ravel()
            parts.append(values / max(1.e-8, np.linalg.norm(values)))
        result.append(np.concatenate(parts)*.5)
    return np.stack(result)
