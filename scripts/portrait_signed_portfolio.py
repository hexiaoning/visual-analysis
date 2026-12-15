"""Small, reproducible streams of signed RGB8 portrait hypotheses."""

from hashlib import sha256

import cv2
import numpy as np
from scipy.stats import qmc


def signed_stream(center, basis, masks, accept, samples=128, *, regional_pairs=0):
    """Emit each feasible image once. accept must check quantized optical replay.

    Each linear support direction has a closed-form maximum on the ternary
    cube. Infeasible corners are skipped, without claiming a constrained optimum.
    A scrambled net then probes beyond the cube with a shorter fallback step.
    """
    if center.ndim != 3 or center.shape[2] != 3 or center.dtype != np.uint8:
        raise ValueError("RGB8 center required")
    if (basis.ndim != 4 or basis.shape[1:] != center.shape or basis.dtype != np.int8
            or not 1 <= len(basis) <= 256 or not isinstance(samples, int) or samples < 0):
        raise ValueError("Invalid signed search space")
    weights = {}
    for name, mask in masks.items():
        mask = np.asarray(mask)
        if mask.shape == center.shape[:2]:
            mask = mask[..., None]
        if (mask.shape != center.shape[:2] + (1,) or not np.isfinite(mask).all()
                or mask.min() < 0 or mask.max() > 1):
            raise ValueError("Masks must be finite regional weights in [0, 1]")
        weights[name] = mask
    seen = set()
    flat = basis.reshape(len(basis), -1).astype(np.int64)

    def attempt(name, coefficients):
        pixels = center + (coefficients @ flat).reshape(center.shape)
        if pixels.min() < 0 or pixels.max() > 255:
            return None
        photo = pixels.astype(np.uint8)
        key = sha256(photo.tobytes()).digest()
        if key in seen:
            return None
        seen.add(key)
        proof = accept(photo)
        if proof is not None:
            return name, coefficients.copy(), photo, proof
        return None

    baseline = attempt("unchanged", np.zeros(len(basis), np.int64))
    if baseline is None:
        raise ValueError("The center failed optical replay")
    yield baseline
    offsets = (
        ("horizontal", cv2.Sobel(center, cv2.CV_16S, 1, 0)),
        ("vertical", cv2.Sobel(center, cv2.CV_16S, 0, 1)),
        ("texture", 8 * (center.astype(np.int32) - cv2.GaussianBlur(center, (0, 0), 1.0))),
    )
    for region, mask in weights.items():
        for label, offset in offsets:
            objective = flat @ np.rint(mask * offset).astype(np.int64).ravel()
            for sign in (-1, 1):
                corner = np.where(sign * objective > 0, 1, -1).astype(np.int64)
                result = attempt(f"{region}/{label}/{sign}", corner)
                if result is not None:
                    yield result
    if samples:
        seed = int.from_bytes(sha256(center.tobytes()).digest()[:4], "big")
        net = qmc.Sobol(len(basis), scramble=True, seed=seed)
        points = net.random_base2((samples - 1).bit_length())[:samples]
        for index, point in enumerate(points):
            vector = np.rint((2 * point - 1) * 3)
            for scale in (1.0, .55):
                coeff = np.rint(scale * vector).astype(np.int64)
                result = attempt(f"net/{index}/{scale:g}", coeff)
                if result is not None:
                    yield result
                    break
    if regional_pairs:
        from portrait_regional_corners import regional_corners
        for name, coeff, _ in regional_corners(basis, weights, regional_pairs):
            result = attempt(f"{name}/variation", coeff)
            if result is not None:
                yield result
