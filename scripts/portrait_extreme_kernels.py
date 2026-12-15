"""Sample spatial responses across the widest range of fitted blur footprints."""
from hashlib import sha256

import cv2
import numpy as np
from scipy.stats import qmc
from portrait_kernel_disagreement import weak_part
from portrait_local_consistency import decompose


def spread(kernel):
    k = np.asarray(kernel, dtype=np.float64)
    if (k.ndim != 2 or not all(s % 2 for s in k.shape) or not np.isfinite(k).all()
            or k.min() < 0 or k.max() <= 0):
        raise ValueError("Expected a nonnegative odd-sized PSF")
    y, x = np.indices(k.shape)
    p = k/k.sum()
    return float(np.sum(p*((x-(x*p).sum())**2+(y-(y*p).sum())**2)))


def proposals(pairs, index, base, mask, kernels):
    if (len(kernels) < 2 or not 0 <= index < len(kernels)
            or pairs.shape != (len(kernels), 2, *base.shape)
            or base.dtype != np.uint8 or mask.shape != (*base.shape[:2], 1)
            or mask.min() < 0 or mask.max() > 1 or not np.isfinite(mask).all()
            or not np.isfinite(pairs).all()):
        raise ValueError("Expected aligned inverse pairs and camera kernels")
    order = sorted(range(len(kernels)), key=lambda j: spread(kernels[j]))
    if index not in (order[0], order[-1]):
        return
    j = order[0] if index == order[-1] else order[-1]
    first, second = pairs[index]
    a, b = pairs[j]
    low, high, color = decompose(first-base)
    slow, fast, shade = decompose(second-first)
    alpha = .25 + .25*mask
    beta = .75 + .25*mask
    center = base + alpha*(low+1.5*high) + beta*(slow+1.5*fast+shade) + 1.25*color
    gap = weak_part((b-a)-(second-first), kernels[index])
    scale = max(.25, float(np.sqrt(np.mean(gap**2))))
    variation = (1.-mask)*gap/scale
    texture = (1.-mask)*(alpha*high+beta*fast)
    seed = int.from_bytes(sha256(base.tobytes()).digest()[:4], "big")
    net = qmc.Sobol(12, seed=seed, scramble=True)
    for rank, vector in enumerate(net.random_base2(7)):
        grid = (2.*vector.reshape(2, 2, 3)-1.).astype(np.float32)
        f = cv2.resize(grid, base.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        w = .55 + .30*f[..., :1]
        v = .14 + .42*f[..., 1:2]
        c = .45*f[..., 2:]
        yield f"{j}/local/{rank}", center + w*variation + v*texture + c*(1.-mask)*color
