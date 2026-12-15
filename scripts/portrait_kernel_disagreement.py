"""Signed changes between inversions of a single portrait under different kernels."""
from hashlib import sha256
from itertools import product
from numbers import Integral

import cv2
import numpy as np
from scipy import fft
from scipy.stats import qmc

from portrait_local_consistency import decompose


def weak_part(delta, kernel, ridge=.01):
    """Suppress corrections already strongly measured by the camera."""
    k = np.asarray(kernel, dtype=np.float64)
    if (k.ndim != 2 or not all(n % 2 for n in k.shape) or not np.isfinite(k).all()
            or k.min() < 0 or k.max() <= 0 or not np.isfinite(ridge) or ridge <= 0
            or delta.ndim != 3 or not delta.size or delta.shape[-1] != 3
            or not np.isfinite(delta).all()):
        raise ValueError("Expected a finite correction and nonnegative odd PSF")
    pad = max(16, max(k.shape)//2)
    data = np.pad(delta.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode='reflect')
    shape = data.shape[:2]
    power = np.abs(fft.rfft2(k/k.sum(), s=shape))**2
    attenuation = np.float32(ridge/(power+ridge))
    result = fft.irfft2(fft.rfft2(data, axes=(0, 1))*attenuation[..., None],
                        s=shape, axes=(0, 1))
    return result[pad:-pad, pad:-pad]


def _variations(variation, texture, mask, base, mode):
    """Produce continuous adjustments on the native grid outside facial landmarks."""
    if mode == "periphery":
        for weight in (.25, .375, .5, .625, .75):
            for gain in (-.25, -.125, 0., .125, .25):
                yield f"periphery/{weight}/{gain}", weight*variation, gain*(1.-mask)*texture
    elif mode in ("corners", "joint"):
        for pattern in product((-1., 1.), repeat=4):
            grid = np.float32(pattern).reshape(2, 2)
            f = cv2.resize(grid, base.shape[1::-1], interpolation=cv2.INTER_LINEAR)[..., None]
            tag = "".join("+" if v > 0 else "-" for v in pattern)
            if mode == "joint":
                for amount, offset in ((.375, 0.), (.625, .1), (.75, .2)):
                    yield f"joint/{tag}/{amount}", amount*variation, (offset+.35*f)*(1.-mask)*texture
                continue
            yield f"mix/{tag}", (.5+.43*f)*variation, 0.
            yield f"texture/{tag}", .5*variation, .35*f*(1.-mask)*texture
    elif mode == "smooth":
        seed = int.from_bytes(sha256(base.tobytes()).digest()[:4], "big")
        net = qmc.Sobol(18, seed=seed, scramble=True)
        for k, vector in enumerate(net.random_base2(6)):
            grid = (2.*vector.reshape(3, 3, 2)-1.).astype(np.float32)
            f = cv2.resize(grid, base.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            yield f"field/{k}", (.55+.35*f[..., :1])*variation, (.10+.28*f[..., 1:])*(1.-mask)*texture


def proposals(pairs, index, base, mask, kernel, *, mode="global"):
    """Yield unclipped targets. Quantization and camera verification are mandatory downstream."""
    if (mode not in ("global", "periphery", "corners", "smooth", "joint")
            or not isinstance(index, Integral) or pairs.ndim != 5 or len(pairs) < 2
            or not 0 <= index < len(pairs) or pairs.dtype not in (np.float32, np.float64)
            or base.dtype != np.uint8 or pairs.shape[1:] != (2, *base.shape)
            or not base.size or base.shape[-1] != 3 or not np.isfinite(pairs).all()
            or mask.shape != (*base.shape[:2], 1) or not np.isfinite(mask).all()
            or mask.min() < 0 or mask.max() > 1):
        raise ValueError("Invalid pair stack, mode or regional weight")
    first, second = pairs[index]
    low, high, color = decompose(first-base)
    slow, fast, shade = decompose(second-first)
    alpha = .25 + .25*mask
    beta = .75 + .25*mask
    center = base + alpha*(low+1.5*high) + beta*(slow+1.5*fast+shade) + 1.25*color
    if mode == "global":
        yield "center", center
    for j, (a, b) in enumerate(pairs):
        if j == index:
            continue
        gap = weak_part((b-a)-(second-first), kernel)
        if mode == "global":
            baseline = weak_part(a-first, kernel)
            for label, direction in (('base', baseline), ('gap', gap), ('both', baseline+gap)):
                rms = max(.25, float(np.sqrt(np.mean(direction**2))))
                for weight in (-1., -.5, .5, 1.):
                    for zone, blend in (('all', 1.), ('outside', 1.-mask)):
                        yield f"{j}/{label}/{weight}/{zone}", center + (weight/rms)*direction*blend
        else:
            rms = max(.25, float(np.sqrt(np.mean(gap**2))))
            variation = (1.-mask)*gap/rms
            texture = alpha*high+beta*fast
            for name, move, adjustment in _variations(variation, texture, mask, base, mode):
                yield f"{j}/{name}", center + move + adjustment
