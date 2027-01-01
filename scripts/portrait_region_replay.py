"""Choose local facial details from two independently fitted views of one input."""
import cv2
import numpy as np

BOXES = ((128, 192, 128), (256, 192, 128), (196, 268, 120), (176, 330, 160))


def weights():
    """Partition the measured face with soft transitions and a symmetric exterior."""
    mask = np.zeros((4, 512, 512), 'f')
    for m, (x, y, w) in zip(mask, BOXES):
        m[y:y+88, x:x+w] = 1
    mask[2, :280] = 0
    mask[2, 335:] = 0
    soft = np.stack([cv2.GaussianBlur(m, (49, 49), 9) for m in mask])
    total = soft.sum(0)
    return soft/np.maximum(total, 1.), np.maximum(1.-total, 0.)


def blend(pair, masks, code):
    if pair.shape != (2, 512, 512, 3) or pair.dtype != np.uint8 or not 0 <= code < 16:
        raise ValueError("Expected two BGR crops and a four-bit selection")
    parts, outside = masks
    alpha = outside*.5
    for j in range(4):
        if code & (1 << j):
            alpha += parts[j]
    return np.rint(pair[0]+alpha[..., None]*(pair[1].astype('f')-pair[0])).clip(0, 255).astype('uint8')


def regional_cost(replays, observation):
    """Compute error relative to local contrast at two spatial scales."""
    if replays.shape != (2, 512, 512, 3) or observation.shape != replays.shape[1:]:
        raise ValueError("Expected two replays and an observation")
    gray = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in [*replays, observation]]
    costs = np.zeros((2, 4))
    for s in (1.6, 6.):
        a, b, target = [z-cv2.GaussianBlur(z, (0, 0), s) for z in gray]
        for j, (x, y, w) in enumerate(BOXES):
            roi = np.s_[y:y+88, x:x+w]
            for k, p in enumerate([a, b]):
                costs[k, j] += np.mean((p[roi]-target[roi])**2)/(4+np.mean(target[roi]**2))
    return costs


def best_code(cost):
    if cost.shape != (2, 4) or not np.isfinite(cost).all():
        raise ValueError("Expected four finite regional costs per view")
    return sum(1 << j for j in range(4) if cost[1, j] < cost[0, j])
